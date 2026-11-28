from __future__ import annotations

import pandas as pd

from common import (
    PROCESSED_DIR,
    SYSTEMS_DIR,
    TABLES_DIR,
    ensure_dirs,
    evaluate_name,
    load_system_dir,
    parse_clustering,
    truth_dir_for_split,
)


def load_gold() -> dict[str, dict[int, set[str]]]:
    result = {}
    for path in sorted(truth_dir_for_split("test").glob("*.clust.xml")):
        memberships, _ = parse_clustering(path)
        result[path.name[:-10]] = memberships
    return result


def main() -> None:
    ensure_dirs()
    gold = load_gold()
    corpus = pd.read_csv(PROCESSED_DIR / "test_corpus.csv")
    all_rows = []
    summary_rows = []

    system_dirs = sorted(path for path in SYSTEMS_DIR.iterdir() if path.is_dir())
    if not system_dirs:
        raise FileNotFoundError("reports/systems 下没有系统目录，请先运行 03 和 04。")

    for system_dir in system_dirs:
        predictions = load_system_dir(system_dir)
        system_rows = []
        for person_key, gold_memberships in gold.items():
            metrics = evaluate_name(gold_memberships, predictions.get(person_key, {}))
            metrics.update({"system": system_dir.name, "person_key": person_key})
            all_rows.append(metrics)
            system_rows.append(metrics)
        frame = pd.DataFrame(system_rows)
        summary_rows.append(
            {
                "system": system_dir.name,
                "names": len(frame),
                "macro_purity": frame["purity"].mean(),
                "macro_inverse_purity": frame["inverse_purity"].mean(),
                "macro_purity_ip_f": frame["purity_ip_f"].mean(),
                "macro_b3_precision": frame["b3_precision"].mean(),
                "macro_b3_recall": frame["b3_recall"].mean(),
                "macro_b3_f": frame["b3_f"].mean(),
                "avg_true_clusters": frame["true_clusters"].mean(),
                "avg_pred_clusters": frame["pred_clusters"].mean(),
                "overlap_docs_total": int(frame["overlap_docs"].sum()),
            }
        )

    per_name = pd.DataFrame(all_rows)
    summary = pd.DataFrame(summary_rows).sort_values("macro_b3_f", ascending=False)
    per_name.to_csv(TABLES_DIR / "05_per_name_metrics_test.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(TABLES_DIR / "05_metrics_test.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))
    print("\n说明：该表用于调试和误差分析；WePS 允许重叠实体，正式结果以 06 的官方 scorer 为准。")


if __name__ == "__main__":
    main()
