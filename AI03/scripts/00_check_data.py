from __future__ import annotations

from pathlib import Path

import pandas as pd

from common import TABLES_DIR, WEPS_ROOT, ensure_dirs, truth_dir_for_split


def count_actual_page_files(web_root: Path) -> int:
    if not web_root.is_dir():
        return 0
    return sum(1 for path in web_root.rglob("*") if path.is_file())


def main() -> None:
    ensure_dirs()
    rows = []
    critical_errors = []

    for split in ["training", "test"]:
        split_dir = WEPS_ROOT / split
        desc_dir = split_dir / "description_files"
        truth_dir = truth_dir_for_split(split)
        web_dir = split_dir / "web_pages"
        link_file = split_dir / "web_pages.lnk"
        row = {
            "split": split,
            "split_dir_exists": split_dir.is_dir(),
            "description_files": len(list(desc_dir.glob("*.xml"))) if desc_dir.is_dir() else 0,
            "truth_files": len(list(truth_dir.glob("*.clust.xml"))) if truth_dir.is_dir() else 0,
            "web_pages_dir_exists": web_dir.is_dir(),
            "web_page_files": count_actual_page_files(web_dir),
            "link_pointer_exists": link_file.is_file(),
            "link_pointer": link_file.read_text(encoding="utf-8", errors="ignore").strip() if link_file.is_file() else "",
        }
        rows.append(row)
        if not desc_dir.is_dir() or row["description_files"] == 0:
            critical_errors.append(f"{split}: description_files 缺失或为空")
        if not truth_dir.is_dir() or row["truth_files"] == 0:
            critical_errors.append(f"{split}: truth_files 缺失或为空")

    scorer_jar = WEPS_ROOT / "scorer" / "wepsEvaluation.jar"
    rows.append(
        {
            "split": "scorer",
            "split_dir_exists": (WEPS_ROOT / "scorer").is_dir(),
            "description_files": 0,
            "truth_files": 0,
            "web_pages_dir_exists": False,
            "web_page_files": 0,
            "link_pointer_exists": scorer_jar.is_file(),
            "link_pointer": str(scorer_jar),
        }
    )
    if not scorer_jar.is_file():
        critical_errors.append("scorer/wepsEvaluation.jar 缺失")

    output = pd.DataFrame(rows)
    output_path = TABLES_DIR / "00_dataset_check.csv"
    output.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(output.to_string(index=False))
    print(f"\n已保存：{output_path}")

    for split in ["training", "test"]:
        web_count = int(output.loc[output["split"] == split, "web_page_files"].iloc[0])
        if web_count == 0:
            print(
                f"[重要警告] {split}/web_pages 中未发现实际网页。GitHub 克隆只带 web_pages.lnk，"
                "需要把网页压缩包解压并整理为该目录。没有网页正文时只能使用 URL 特征，分数通常会明显偏低。"
            )

    train_link = output.loc[output["split"] == "training", "link_pointer"].astype(str).iloc[0]
    test_link = output.loc[output["split"] == "test", "link_pointer"].astype(str).iloc[0]
    if train_link and test_link and train_link == test_link:
        print("[警告] 仓库中的 training/test web_pages.lnk 内容相同，请不要据此认定测试网页已正确下载。")

    if critical_errors:
        print("\n检查未通过：")
        for error in critical_errors:
            print(" -", error)
        raise SystemExit(1)
    print("\n基础 XML 与 scorer 检查通过。")


if __name__ == "__main__":
    main()
