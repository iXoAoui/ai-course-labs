from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from common import TABLES_DIR, WEPS_ROOT, ensure_dirs, parse_description


USER_AGENT = (
    "Mozilla/5.0 (compatible; WePS-1-recovery/1.0; "
    "+https://github.com/javier-artiles/weps)"
)


def request_bytes(url: str, timeout: int, max_bytes: int) -> tuple[int, str, bytes]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        status = int(getattr(response, "status", response.getcode()))
        content_type = response.headers.get("Content-Type", "")
        data = response.read(max_bytes + 1)
    return status, content_type, data[:max_bytes]


def find_wayback_snapshot(url: str, timestamp: str, timeout: int) -> str | None:
    query = urllib.parse.urlencode({"url": url, "timestamp": timestamp})
    api_url = f"https://archive.org/wayback/available?{query}"
    status, _, raw = request_bytes(api_url, timeout=timeout, max_bytes=2_000_000)
    if status >= 400:
        return None
    payload = json.loads(raw.decode("utf-8", errors="replace"))
    closest = payload.get("archived_snapshots", {}).get("closest", {})
    if closest.get("available") and closest.get("url"):
        return str(closest["url"])
    return None


def save_page(output_path: Path, raw: bytes, source_url: str, content_type: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        b"<!-- Recovered for a WePS-1 experiment. "
        + f"Source: {source_url}; Content-Type: {content_type}".encode("utf-8", errors="replace")
        + b" -->\n"
    )
    output_path.write_bytes(header + raw)


def recover_one(
    url: str,
    output_path: Path,
    timestamp: str,
    timeout: int,
    max_bytes: int,
    live_fallback: bool,
) -> dict:
    if not url:
        return {"source": "", "fetch_url": "", "status": "", "content_type": "", "bytes": 0, "error": "empty_url"}

    try:
        snapshot_url = find_wayback_snapshot(url, timestamp=timestamp, timeout=timeout)
        if snapshot_url:
            status, content_type, raw = request_bytes(snapshot_url, timeout=timeout, max_bytes=max_bytes)
            if status < 400 and raw:
                save_page(output_path, raw, snapshot_url, content_type)
                return {
                    "source": "wayback",
                    "fetch_url": snapshot_url,
                    "status": status,
                    "content_type": content_type,
                    "bytes": len(raw),
                    "error": "",
                }

        if live_fallback:
            status, content_type, raw = request_bytes(url, timeout=timeout, max_bytes=max_bytes)
            if status < 400 and raw:
                save_page(output_path, raw, url, content_type)
                return {
                    "source": "live",
                    "fetch_url": url,
                    "status": status,
                    "content_type": content_type,
                    "bytes": len(raw),
                    "error": "",
                }

        return {
            "source": "",
            "fetch_url": snapshot_url or "",
            "status": "",
            "content_type": "",
            "bytes": 0,
            "error": "no_snapshot" if not live_fallback else "no_snapshot_or_live_page",
        }
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        return {
            "source": "",
            "fetch_url": "",
            "status": "",
            "content_type": "",
            "bytes": 0,
            "error": f"{type(exc).__name__}: {exc}",
        }


def iter_docs(split: str):
    desc_dir = WEPS_ROOT / split / "description_files"
    for desc_path in sorted(desc_dir.glob("*.xml")):
        _, docs = parse_description(desc_path)
        for doc in docs:
            yield desc_path.stem, int(doc["doc_rank"]), str(doc.get("url") or "")


def write_recovery_log(rows: list[dict], log_path: Path) -> None:
    log = pd.DataFrame(rows)
    if len(log):
        log = log.drop_duplicates(["split", "person_key", "doc_rank"], keep="last")
    log.to_csv(log_path, index=False, encoding="utf-8-sig")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recover substitute WePS-1 web page bodies from Wayback Machine or live URLs."
    )
    parser.add_argument("--splits", nargs="+", default=["training", "test"], choices=["training", "test"])
    parser.add_argument("--timestamp", default="200706", help="Wayback target timestamp, e.g. 200706 or 20070101.")
    parser.add_argument("--timeout", type=int, default=20)
    parser.add_argument("--sleep", type=float, default=0.8, help="Delay between requests in single-worker mode.")
    parser.add_argument("--workers", type=int, default=1, help="Number of concurrent recovery workers.")
    parser.add_argument("--max-bytes", type=int, default=2_000_000)
    parser.add_argument("--limit", type=int, default=0, help="Optional maximum number of documents for a test run.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--retry-failed", action="store_true", help="Retry URLs already marked as failed in the log.")
    parser.add_argument("--live-fallback", action="store_true", help="Fetch current live URLs when no archive exists.")
    args = parser.parse_args()

    ensure_dirs()
    rows = []
    log_path = TABLES_DIR / "09_web_page_recovery_log.csv"
    known_failed: set[tuple[str, str, int]] = set()
    if log_path.exists() and not args.retry_failed:
        old_log = pd.read_csv(log_path, keep_default_na=False)
        failed = old_log[
            old_log["path"].astype(str).eq("")
            & old_log["error"].astype(str).ne("")
        ]
        known_failed = {
            (str(row.split), str(row.person_key), int(row.doc_rank))
            for row in failed.itertuples(index=False)
        }
        rows.extend(old_log.to_dict("records"))

    tasks = []
    for split in args.splits:
        web_root = WEPS_ROOT / split / "web_pages"
        web_root.mkdir(parents=True, exist_ok=True)
        for person_key, rank, url in iter_docs(split):
            output_path = web_root / person_key / str(rank) / "index.html"
            if output_path.exists() and not args.overwrite:
                rows.append(
                    {
                        "split": split,
                        "person_key": person_key,
                        "doc_rank": rank,
                        "url": url,
                        "source": "existing",
                        "fetch_url": "",
                        "status": "",
                        "content_type": "",
                        "bytes": output_path.stat().st_size,
                        "path": str(output_path),
                        "error": "",
                    }
                )
                continue

            if (split, person_key, rank) in known_failed:
                continue

            tasks.append((split, person_key, rank, url, output_path))
            if args.limit and len(tasks) >= args.limit:
                break
        if args.limit and len(tasks) >= args.limit:
            break

    attempted = 0

    def run_task(task: tuple[str, str, int, str, Path]) -> dict:
        split, person_key, rank, url, output_path = task
        result = recover_one(
            url=url,
            output_path=output_path,
            timestamp=args.timestamp,
            timeout=args.timeout,
            max_bytes=args.max_bytes,
            live_fallback=args.live_fallback,
        )
        result.update(
            {
                "split": split,
                "person_key": person_key,
                "doc_rank": rank,
                "url": url,
                "path": str(output_path) if output_path.exists() else "",
            }
        )
        return result

    if args.workers <= 1:
        for task in tasks:
            rows.append(run_task(task))
            attempted += 1

            if attempted % 25 == 0:
                print(f"attempted={attempted}, recovered={sum(1 for row in rows if row.get('path'))}")
                write_recovery_log(rows, log_path)
            time.sleep(args.sleep)
    else:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
            futures = [executor.submit(run_task, task) for task in tasks]
            for future in as_completed(futures):
                rows.append(future.result())
                attempted += 1
                if attempted % 25 == 0:
                    print(f"attempted={attempted}, recovered={sum(1 for row in rows if row.get('path'))}")
                    write_recovery_log(rows, log_path)

    write_recovery_log(rows, log_path)
    log = pd.DataFrame(rows).drop_duplicates(["split", "person_key", "doc_rank"], keep="last")
    recovered = int(log["path"].astype(str).ne("").sum()) if len(log) else 0
    print(f"Saved recovery log: {log_path}")
    print(f"Recovered or found existing pages: {recovered}/{len(log)}")


if __name__ == "__main__":
    main()
