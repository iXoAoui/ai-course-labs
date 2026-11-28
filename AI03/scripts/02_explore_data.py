from __future__ import annotations

from collections import Counter, defaultdict

import matplotlib.pyplot as plt
import pandas as pd

from common import FIGURES_DIR, PROCESSED_DIR, TABLES_DIR, ensure_dirs


def gold_stats(truth: pd.DataFrame) -> tuple[pd.DataFrame, list[int]]:
    discarded_mask = truth["is_discarded"].astype(str).str.lower().eq("true")
    valid = truth[~discarded_mask].copy()
    name_rows = []
    cluster_sizes: list[int] = []
    for person_key, group in valid.groupby("person_key"):
        memberships: dict[int, set[str]] = defaultdict(set)
        for row in group.itertuples(index=False):
            memberships[int(row.doc_rank)].add(str(row.true_entity_id))
        entity_counts = Counter()
        for labels in memberships.values():
            for label in labels:
                entity_counts[label] += 1
        cluster_sizes.extend(entity_counts.values())
        name_rows.append(
            {
                "person_key": person_key,
                "evaluated_docs": len(memberships),
                "true_clusters": len(entity_counts),
                "overlap_docs": sum(1 for labels in memberships.values() if len(labels) > 1),
                "largest_cluster": max(entity_counts.values()) if entity_counts else 0,
            }
        )
    return pd.DataFrame(name_rows), cluster_sizes


def save_bar(series: pd.Series, title: str, ylabel: str, output_name: str) -> None:
    plt.figure(figsize=(12, 5))
    series.sort_values(ascending=False).plot(kind="bar")
    plt.title(title)
    plt.xlabel("Person-name set")
    plt.ylabel(ylabel)
    plt.xticks(rotation=90, fontsize=7)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / output_name, dpi=220)
    plt.close()


def main() -> None:
    ensure_dirs()
    all_name_stats = []
    all_cluster_sizes = []
    corpus_frames = []

    for split, prefix in [("training", "train"), ("test", "test")]:
        corpus = pd.read_csv(PROCESSED_DIR / f"{prefix}_corpus.csv")
        truth_file = PROCESSED_DIR / ("train_truth.csv" if split == "training" else "test_truth_official.csv")
        truth = pd.read_csv(truth_file, keep_default_na=False)
        stats, cluster_sizes = gold_stats(truth)
        stats.insert(0, "split", split)
        all_name_stats.append(stats)
        all_cluster_sizes.extend([{"split": split, "cluster_size": x} for x in cluster_sizes])
        corpus_frames.append(corpus.assign(split=split))

    name_stats = pd.concat(all_name_stats, ignore_index=True)
    cluster_sizes_df = pd.DataFrame(all_cluster_sizes)
    corpus_all = pd.concat(corpus_frames, ignore_index=True)

    docs_per_name = corpus_all.groupby(["split", "person_key"]).size().rename("documents").reset_index()
    docs_per_name.to_csv(TABLES_DIR / "02_docs_per_name.csv", index=False, encoding="utf-8-sig")
    name_stats.to_csv(TABLES_DIR / "02_truth_summary.csv", index=False, encoding="utf-8-sig")
    cluster_sizes_df.to_csv(TABLES_DIR / "02_cluster_sizes.csv", index=False, encoding="utf-8-sig")

    train_docs = docs_per_name[docs_per_name["split"] == "training"].set_index("person_key")["documents"]
    save_bar(train_docs, "Training documents per person-name set", "Documents", "fig01_docs_per_name.png")

    train_clusters = name_stats[name_stats["split"] == "training"].set_index("person_key")["true_clusters"]
    save_bar(train_clusters, "Training gold clusters per person-name set", "Gold clusters", "fig02_true_clusters_per_name.png")

    plt.figure(figsize=(8, 5))
    plt.hist(cluster_sizes_df["cluster_size"], bins=25, edgecolor="black")
    plt.title("Gold cluster-size distribution")
    plt.xlabel("Documents in a gold cluster")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig03_cluster_size_distribution.png", dpi=220)
    plt.close()

    plt.figure(figsize=(8, 5))
    clipped = corpus_all["final_chars"].clip(upper=corpus_all["final_chars"].quantile(0.98))
    plt.hist(clipped, bins=35, edgecolor="black")
    plt.title("Document text-length distribution (clipped at 98th percentile)")
    plt.xlabel("Characters in final_text")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig04_text_length_distribution.png", dpi=220)
    plt.close()

    print("数据探索完成，表格位于 reports/tables，图片位于 reports/figures。")


if __name__ == "__main__":
    main()
