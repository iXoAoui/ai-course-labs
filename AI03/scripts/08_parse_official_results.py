from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from common import FIGURES_DIR, OFFICIAL_EVAL_DIR, TABLES_DIR, ensure_dirs


BCUBED_F = "FMeasure_0.5_BEP-BER"
PURITY_F = "FMeasure_0.5_P-IP"


def read_eval_file(path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep="\t").dropna(axis=1, how="all")
    frame.insert(0, "system", path.stem)
    return frame


def main() -> None:
    ensure_dirs()
    eval_files = sorted(OFFICIAL_EVAL_DIR.glob("*.eval"))
    if not eval_files:
        raise FileNotFoundError("No .eval files found. Run scripts/06_run_official_scorer.py first.")

    frames = [read_eval_file(path) for path in eval_files]
    all_rows = pd.concat(frames, ignore_index=True)

    average = all_rows[all_rows["topic"].eq("Average")].copy()
    per_name = all_rows[~all_rows["topic"].eq("Average")].copy()

    average = average.sort_values([BCUBED_F, PURITY_F], ascending=False).reset_index(drop=True)
    average.to_csv(TABLES_DIR / "08_official_eval_summary.csv", index=False, encoding="utf-8-sig")
    per_name.to_csv(TABLES_DIR / "08_official_eval_per_name.csv", index=False, encoding="utf-8-sig")

    plot_rows = average[
        average["system"].isin(
            [
                "AI03",
                "AI03_TFIDF",
                "AI03_TFIDF_CHAR",
                "AI03_TFIDF_SVD",
                "AI03_TFIDF_CHAR_SVD",
                "ALL_IN_ONE",
                "ONE_IN_ONE",
                "COMBINED_BASELINE",
            ]
        )
    ].copy()
    plot_rows = plot_rows.sort_values(BCUBED_F, ascending=False)

    x = range(len(plot_rows))
    width = 0.36
    plt.figure(figsize=(10, 5))
    plt.bar([i - width / 2 for i in x], plot_rows[BCUBED_F], width, label="B-Cubed F")
    plt.bar([i + width / 2 for i in x], plot_rows[PURITY_F], width, label="Purity/IP F")
    plt.xticks(list(x), plot_rows["system"], rotation=25, ha="right")
    plt.ylim(0, 1.05)
    plt.ylabel("Official WePS score")
    plt.title("Official WePS-1 evaluation")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig09_official_model_comparison.png", dpi=220)
    plt.close()

    ai03 = per_name[per_name["system"].eq("AI03")].sort_values(BCUBED_F)
    if len(ai03) > 20:
        ai03 = pd.concat([ai03.head(10), ai03.tail(10)]).drop_duplicates("topic")
    plt.figure(figsize=(11, 5))
    plt.bar(ai03["topic"], ai03[BCUBED_F])
    plt.xticks(rotation=70, ha="right", fontsize=8)
    plt.ylim(0, 1.05)
    plt.ylabel("Official B-Cubed F")
    plt.title("AI03 per-name official performance")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig10_official_ai03_per_name.png", dpi=220)
    plt.close()

    print("Official summary saved to reports/tables/08_official_eval_summary.csv")
    print(average[["system", "BEP", "BER", BCUBED_F, PURITY_F, "IP", "P", "PJ", "PM", "PR"]].to_string(index=False))


if __name__ == "__main__":
    main()
