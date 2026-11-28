from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIGURES_DIR, TABLES_DIR, ensure_dirs


def main() -> None:
    ensure_dirs()
    summary = pd.read_csv(TABLES_DIR / "05_metrics_test.csv")
    per_name = pd.read_csv(TABLES_DIR / "05_per_name_metrics_test.csv")

    ordered = summary.sort_values("macro_b3_f", ascending=False).reset_index(drop=True)
    x = np.arange(len(ordered))
    width = 0.36
    plt.figure(figsize=(10, 5))
    plt.bar(x - width / 2, ordered["macro_b3_f"], width, label="B-Cubed F")
    plt.bar(x + width / 2, ordered["macro_purity_ip_f"], width, label="Purity/IP F")
    plt.xticks(x, ordered["system"], rotation=25, ha="right")
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title("System comparison on the WePS-1 test set")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig06_model_comparison.png", dpi=220)
    plt.close()

    if "AI03" in set(ordered["system"]):
        best_system = "AI03"
    else:
        preferred = [x for x in ordered["system"] if x.startswith("AI03_")]
        best_system = preferred[0] if preferred else ordered.iloc[0]["system"]
    best = per_name[per_name["system"] == best_system].sort_values("b3_f")
    if len(best) > 20:
        best = pd.concat([best.head(10), best.tail(10)]).drop_duplicates("person_key")
    plt.figure(figsize=(11, 5))
    plt.bar(best["person_key"], best["b3_f"])
    plt.xticks(rotation=70, ha="right", fontsize=8)
    plt.ylim(0, 1.05)
    plt.ylabel("B-Cubed F")
    plt.title(f"Per-name performance: {best_system} (10 lowest and 10 highest)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig07_per_name_bcubed_f.png", dpi=220)
    plt.close()

    best_all = per_name[per_name["system"] == best_system]
    plt.figure(figsize=(6, 6))
    plt.scatter(best_all["true_clusters"], best_all["pred_clusters"], alpha=0.75)
    max_value = max(best_all["true_clusters"].max(), best_all["pred_clusters"].max())
    plt.plot([0, max_value], [0, max_value], linestyle="--")
    plt.xlabel("Gold cluster count")
    plt.ylabel("Predicted cluster count")
    plt.title(f"Gold vs predicted cluster counts: {best_system}")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig08_cluster_count_scatter.png", dpi=220)
    plt.close()

    key_results = ordered[[
        "system", "macro_purity", "macro_inverse_purity", "macro_purity_ip_f",
        "macro_b3_precision", "macro_b3_recall", "macro_b3_f", "avg_pred_clusters",
    ]]
    key_results.to_csv(TABLES_DIR / "07_report_key_results.csv", index=False, encoding="utf-8-sig")
    print(f"报告图已生成。当前本地指标最佳 AI03 系统：{best_system}")


if __name__ == "__main__":
    main()
