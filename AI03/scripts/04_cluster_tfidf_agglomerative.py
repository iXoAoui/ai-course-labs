from __future__ import annotations

import shutil
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (
    FIGURES_DIR,
    PROCESSED_DIR,
    SYSTEMS_DIR,
    TABLES_DIR,
    build_feature_matrix,
    cluster_feature_matrix,
    dataframe_to_prediction,
    ensure_dirs,
    evaluate_name,
    parse_clustering,
    truth_dir_for_split,
    write_clustering,
)

THRESHOLDS = np.round(np.arange(0.20, 0.91, 0.05), 2)
SVD_REQUIRED_GAIN = 0.05
MODEL_CONFIGS = {
    "AI03_TFIDF": {"use_svd": False, "use_char": False},
    "AI03_TFIDF_CHAR": {"use_svd": False, "use_char": True},
    "AI03_TFIDF_SVD": {"use_svd": True, "use_char": False},
    "AI03_TFIDF_CHAR_SVD": {"use_svd": True, "use_char": True},
}


def load_gold(split: str) -> dict[str, dict[int, set[str]]]:
    result = {}
    for path in sorted(truth_dir_for_split(split).glob("*.clust.xml")):
        memberships, _ = parse_clustering(path)
        result[path.name[:-10]] = memberships
    return result


def prepare_features(corpus: pd.DataFrame, config: dict) -> dict[str, tuple[pd.DataFrame, np.ndarray]]:
    cache = {}
    for person_key, group in corpus.groupby("person_key", sort=True):
        group = group.sort_values("doc_rank").reset_index(drop=True)
        person_name = str(group["person_name"].iloc[0])
        texts = group["final_text"].fillna("").astype(str).tolist()
        x = build_feature_matrix(texts, person_name=person_name, **config)
        cache[person_key] = (group, x)
    return cache


def tune_model(model_name: str, cache, gold) -> pd.DataFrame:
    rows = []
    for threshold in THRESHOLDS:
        per_name = []
        for person_key, (group, x) in cache.items():
            if person_key not in gold:
                continue
            labels = cluster_feature_matrix(x, threshold)
            prediction = dataframe_to_prediction(group, labels)
            metrics = evaluate_name(gold[person_key], prediction)
            metrics["person_key"] = person_key
            per_name.append(metrics)
        frame = pd.DataFrame(per_name)
        rows.append(
            {
                "model": model_name,
                "threshold": threshold,
                "macro_purity": frame["purity"].mean(),
                "macro_inverse_purity": frame["inverse_purity"].mean(),
                "macro_purity_ip_f": frame["purity_ip_f"].mean(),
                "macro_b3_precision": frame["b3_precision"].mean(),
                "macro_b3_recall": frame["b3_recall"].mean(),
                "macro_b3_f": frame["b3_f"].mean(),
                "avg_pred_clusters": frame["pred_clusters"].mean(),
            }
        )
        print(model_name, "threshold=", threshold, "macro_b3_f=", round(rows[-1]["macro_b3_f"], 4))
    return pd.DataFrame(rows)


def write_test_system(model_name: str, cache, threshold: float) -> None:
    output_dir = SYSTEMS_DIR / model_name
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for person_key, (group, x) in cache.items():
        labels = cluster_feature_matrix(x, threshold)
        prediction = dataframe_to_prediction(group, labels)
        write_clustering(output_dir / f"{person_key}.clust.xml", prediction)
    print(f"已生成测试集系统输出：{output_dir}")


def main() -> None:
    ensure_dirs()
    train = pd.read_csv(PROCESSED_DIR / "train_corpus.csv").fillna("")
    test = pd.read_csv(PROCESSED_DIR / "test_corpus.csv").fillna("")
    gold_train = load_gold("training")

    tuning_frames = []
    best_rows = []
    for model_name, config in MODEL_CONFIGS.items():
        train_cache = prepare_features(train, config)
        tuning = tune_model(model_name, train_cache, gold_train)
        tuning_frames.append(tuning)
        best = tuning.sort_values(["macro_b3_f", "macro_purity_ip_f"], ascending=False).iloc[0]
        best_rows.append(best.to_dict())

        test_cache = prepare_features(test, config)
        write_test_system(model_name, test_cache, float(best["threshold"]))

    tuning_all = pd.concat(tuning_frames, ignore_index=True)
    best_df = pd.DataFrame(best_rows)
    tuning_all.to_csv(TABLES_DIR / "04_threshold_tuning_train.csv", index=False, encoding="utf-8-sig")
    best_df.to_csv(TABLES_DIR / "04_best_params.csv", index=False, encoding="utf-8-sig")

    # SVD can slightly improve training scores while collapsing sparse entity cues.
    # Keep the final AI03 system conservative unless SVD brings a clear gain.
    best_df["uses_svd"] = best_df["model"].astype(str).str.contains("SVD")
    best_overall = best_df.sort_values(
        ["macro_b3_f", "macro_purity_ip_f"], ascending=False
    ).iloc[0]
    non_svd = best_df[~best_df["uses_svd"]].copy()
    if len(non_svd):
        best_non_svd = non_svd.sort_values(
            ["macro_b3_f", "macro_purity_ip_f"], ascending=False
        ).iloc[0]
    else:
        best_non_svd = best_overall

    if bool(best_overall["uses_svd"]) and (
        float(best_overall["macro_b3_f"]) - float(best_non_svd["macro_b3_f"])
    ) < SVD_REQUIRED_GAIN:
        global_best = best_non_svd
        selection_reason = f"prefer_non_svd_when_svd_gain_below_{SVD_REQUIRED_GAIN:.2f}"
    else:
        global_best = best_overall
        selection_reason = "best_training_macro_b3_f"

    final_selection = pd.DataFrame(
        [
            {
                "final_system": "AI03",
                "source_model": global_best["model"],
                "threshold": global_best["threshold"],
                "macro_b3_f": global_best["macro_b3_f"],
                "macro_purity_ip_f": global_best["macro_purity_ip_f"],
                "selection_reason": selection_reason,
            }
        ]
    )
    final_selection.to_csv(TABLES_DIR / "04_final_selection.csv", index=False, encoding="utf-8-sig")
    source_dir = SYSTEMS_DIR / str(global_best["model"])
    final_dir = SYSTEMS_DIR / "AI03"
    if final_dir.exists():
        shutil.rmtree(final_dir)
    shutil.copytree(source_dir, final_dir)
    print(f"最终系统 AI03 采用：{global_best['model']}，threshold={global_best['threshold']}")

    plt.figure(figsize=(8, 5))
    for model_name, group in tuning_all.groupby("model"):
        plt.plot(group["threshold"], group["macro_b3_f"], marker="o", label=model_name)
    plt.xlabel("Cosine distance threshold")
    plt.ylabel("Macro B-Cubed F (local approximation)")
    plt.title("Training-set threshold tuning")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig05_threshold_tuning_curve.png", dpi=220)
    plt.close()

    print("\n最佳参数：")
    print(best_df[["model", "threshold", "macro_b3_f", "macro_purity_ip_f"]].to_string(index=False))


if __name__ == "__main__":
    main()
