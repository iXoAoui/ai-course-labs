from __future__ import annotations

import shutil

import pandas as pd

from common import PROCESSED_DIR, SYSTEMS_DIR, TABLES_DIR, ensure_dirs, write_clustering


def reset_dir(path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def main() -> None:
    ensure_dirs()
    corpus = pd.read_csv(PROCESSED_DIR / "test_corpus.csv")
    systems = {
        "ALL_IN_ONE": lambda ranks: {int(rank): 0 for rank in ranks},
        "ONE_IN_ONE": lambda ranks: {int(rank): i for i, rank in enumerate(ranks)},
    }
    summary_rows = []
    for system_name, builder in systems.items():
        output_dir = SYSTEMS_DIR / system_name
        reset_dir(output_dir)
        for person_key, group in corpus.groupby("person_key", sort=True):
            ranks = sorted(group["doc_rank"].astype(int).tolist())
            prediction = builder(ranks)
            write_clustering(output_dir / f"{person_key}.clust.xml", prediction)
            summary_rows.append(
                {
                    "system": system_name,
                    "person_key": person_key,
                    "documents": len(ranks),
                    "pred_clusters": len(set(prediction.values())),
                }
            )
        print(f"已生成：{output_dir}")

    pd.DataFrame(summary_rows).to_csv(
        TABLES_DIR / "03_baseline_summary.csv", index=False, encoding="utf-8-sig"
    )


if __name__ == "__main__":
    main()
