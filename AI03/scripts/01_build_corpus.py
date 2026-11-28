from __future__ import annotations

from pathlib import Path

import pandas as pd
from tqdm import tqdm

from common import (
    PROCESSED_DIR,
    TABLES_DIR,
    WEPS_ROOT,
    ensure_dirs,
    extract_page_fields,
    index_person_pages,
    locate_person_dir,
    make_final_text,
    parse_clustering,
    parse_description,
    truth_dir_for_split,
)


def build_split(split: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    split_dir = WEPS_ROOT / split
    desc_dir = split_dir / "description_files"
    web_root = split_dir / "web_pages"
    truth_dir = truth_dir_for_split(split)

    corpus_rows: list[dict] = []
    truth_rows: list[dict] = []

    desc_files = sorted(desc_dir.glob("*.xml"))
    for desc_path in tqdm(desc_files, desc=f"构建 {split} 语料"):
        person_name, docs = parse_description(desc_path)
        person_key = desc_path.stem
        person_dir = locate_person_dir(web_root, person_key)
        page_index = index_person_pages(person_dir)

        for doc in docs:
            rank = int(doc["doc_rank"])
            page_path = page_index.get(rank)
            html_title, html_description, body = extract_page_fields(page_path)
            title = doc["description_title"] or html_title
            snippet = doc["description_snippet"] or html_description
            final_text, domain = make_final_text(title, snippet, body, doc["url"])
            corpus_rows.append(
                {
                    "split": split,
                    "person_key": person_key,
                    "person_name": person_name,
                    "doc_rank": rank,
                    "url": doc["url"],
                    "domain": domain,
                    "title": title,
                    "snippet": snippet,
                    "body_text": body,
                    "final_text": final_text,
                    "page_found": page_path is not None,
                    "page_path": str(page_path) if page_path else "",
                    "body_chars": len(body),
                    "final_chars": len(final_text),
                    "feature_source": (
                        "page+metadata" if body and (title or snippet) else
                        "page" if body else
                        "metadata/url" if (title or snippet) else
                        "url_only"
                    ),
                }
            )

        truth_path = truth_dir / f"{person_key}.clust.xml"
        if truth_path.is_file():
            memberships, discarded = parse_clustering(truth_path)
            for rank, labels in memberships.items():
                for entity_id in sorted(labels):
                    truth_rows.append(
                        {
                            "split": split,
                            "person_key": person_key,
                            "doc_rank": int(rank),
                            "true_entity_id": str(entity_id),
                            "is_discarded": False,
                        }
                    )
            for rank in sorted(discarded):
                truth_rows.append(
                    {
                        "split": split,
                        "person_key": person_key,
                        "doc_rank": int(rank),
                        "true_entity_id": "",
                        "is_discarded": True,
                    }
                )

    corpus = pd.DataFrame(corpus_rows).sort_values(["person_key", "doc_rank"]).reset_index(drop=True)
    truth = pd.DataFrame(truth_rows).sort_values(["person_key", "doc_rank", "true_entity_id"]).reset_index(drop=True)
    summary = {
        "split": split,
        "names": int(corpus["person_key"].nunique()),
        "documents": int(len(corpus)),
        "page_found": int(corpus["page_found"].sum()),
        "page_missing": int((~corpus["page_found"]).sum()),
        "url_only": int((corpus["feature_source"] == "url_only").sum()),
        "empty_final_text": int((corpus["final_chars"] == 0).sum()),
        "avg_body_chars": float(corpus["body_chars"].mean()),
        "avg_final_chars": float(corpus["final_chars"].mean()),
        "gold_rows": int(len(truth)),
        "discarded_rows": int(truth["is_discarded"].sum()) if len(truth) else 0,
    }
    return corpus, truth, summary


def main() -> None:
    ensure_dirs()
    summaries = []
    for split, prefix in [("training", "train"), ("test", "test")]:
        corpus, truth, summary = build_split(split)
        corpus_path = PROCESSED_DIR / f"{prefix}_corpus.csv"
        truth_path = PROCESSED_DIR / ("train_truth.csv" if split == "training" else "test_truth_official.csv")
        corpus.to_csv(corpus_path, index=False, encoding="utf-8-sig")
        truth.to_csv(truth_path, index=False, encoding="utf-8-sig")
        summaries.append(summary)
        print(f"已保存：{corpus_path}")
        print(f"已保存：{truth_path}")

    summary_df = pd.DataFrame(summaries)
    summary_path = TABLES_DIR / "01_corpus_summary.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print("\n", summary_df.to_string(index=False))
    print(f"\n已保存：{summary_path}")
    if (summary_df["page_found"] == 0).any():
        print("\n[重要] 至少一个数据划分没有读取到网页正文。先处理 web_pages，再继续正式调参。")


if __name__ == "__main__":
    main()
