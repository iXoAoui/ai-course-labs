from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


LABEL_NAMES = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech",
}


def require_packages(method: str) -> None:
    missing = []
    try:
        import sklearn  # noqa: F401
    except ImportError:
        missing.append("scikit-learn")

    if method.startswith("sbert"):
        try:
            import sentence_transformers  # noqa: F401
        except ImportError:
            missing.append("sentence-transformers")

    if missing:
        names = " ".join(missing)
        raise SystemExit(
            "Missing dependencies: "
            + ", ".join(missing)
            + f"\nInstall them with: .\\.venv\\Scripts\\python.exe -m pip install {names}"
        )


def slugify_model_name(model_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model_name).strip("_")


def load_agnews(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_path = data_dir / "train-00000-of-00001.parquet"
    test_path = data_dir / "test-00000-of-00001.parquet"
    if train_path.exists() and test_path.exists():
        train_df = pd.read_parquet(train_path)
        test_df = pd.read_parquet(test_path)
        expected = {"text", "label"}
        if set(train_df.columns) != expected or set(test_df.columns) != expected:
            raise ValueError("Expected parquet files with columns: text, label")
        return train_df, test_df

    train_csv = data_dir / "train.csv"
    test_csv = data_dir / "test.csv"
    if train_csv.exists() and test_csv.exists():
        train_df = pd.read_csv(train_csv, header=None, names=["label", "title", "description"])
        test_df = pd.read_csv(test_csv, header=None, names=["label", "title", "description"])
        for df in (train_df, test_df):
            df["label"] = df["label"].astype(int) - 1
            df["text"] = df["title"].fillna("") + " " + df["description"].fillna("")
        return train_df[["text", "label"]], test_df[["text", "label"]]

    raise FileNotFoundError(
        f"Could not find AGNEWS parquet or CSV files under {data_dir}. "
        "Expected train/test parquet files or train.csv/test.csv."
    )


def sample_k_shot(train_df: pd.DataFrame, shot: int, seed: int) -> pd.DataFrame:
    sampled = []
    for label in sorted(LABEL_NAMES):
        class_rows = train_df[train_df["label"] == label]
        sampled.append(class_rows.sample(n=shot, random_state=seed))
    return pd.concat(sampled, ignore_index=True).sample(frac=1.0, random_state=seed)


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred))


def evaluate_tfidf_logreg(
    train_texts: list[str],
    train_labels: np.ndarray,
    test_texts: list[str],
    test_labels: np.ndarray,
) -> tuple[float, np.ndarray]:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=50000),
        LogisticRegression(max_iter=2000, C=10.0),
    )
    model.fit(train_texts, train_labels)
    pred = model.predict(test_texts)
    return accuracy(test_labels, pred), pred


def encode_texts(
    texts: list[str],
    model_name: str,
    batch_size: int,
    cache_path: Path | None = None,
    model=None,
) -> np.ndarray:
    if cache_path is not None and cache_path.exists():
        return np.load(cache_path)

    if model is None:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, embeddings)
    return embeddings


def evaluate_sbert_centroid(
    train_embeddings: np.ndarray,
    train_labels: np.ndarray,
    test_embeddings: np.ndarray,
    test_labels: np.ndarray,
) -> tuple[float, np.ndarray]:
    centroids = []
    for label in sorted(LABEL_NAMES):
        centroid = train_embeddings[train_labels == label].mean(axis=0)
        centroid = centroid / np.linalg.norm(centroid)
        centroids.append(centroid)
    centroids = np.vstack(centroids)
    pred = np.argmax(test_embeddings @ centroids.T, axis=1)
    return accuracy(test_labels, pred), pred


def evaluate_sbert_logreg(
    train_embeddings: np.ndarray,
    train_labels: np.ndarray,
    test_embeddings: np.ndarray,
    test_labels: np.ndarray,
) -> tuple[float, np.ndarray]:
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(max_iter=2000, C=10.0)
    model.fit(train_embeddings, train_labels)
    pred = model.predict(test_embeddings)
    return accuracy(test_labels, pred), pred


def confusion_matrix_dict(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    from sklearn.metrics import confusion_matrix

    labels = sorted(LABEL_NAMES)
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    return pd.DataFrame(
        matrix,
        index=[f"true_{LABEL_NAMES[i]}" for i in labels],
        columns=[f"pred_{LABEL_NAMES[i]}" for i in labels],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache") / "task4")
    parser.add_argument(
        "--method",
        choices=["tfidf_logreg", "sbert_centroid", "sbert_logreg"],
        default="sbert_logreg",
    )
    parser.add_argument(
        "--model-name",
        default="sentence-transformers/all-mpnet-base-v2",
        help="SentenceTransformer model used by sbert_* methods.",
    )
    parser.add_argument("--shots", nargs="+", type=int, default=[5, 10, 20])
    parser.add_argument("--seeds", nargs="+", type=int, default=[13, 21, 42, 87, 100])
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    require_packages(args.method)
    train_df, test_df = load_agnews(args.data_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    y_test = test_df["label"].to_numpy()
    test_texts = test_df["text"].tolist()
    test_embeddings = None
    sbert_model = None
    if args.method.startswith("sbert"):
        from sentence_transformers import SentenceTransformer

        sbert_model = SentenceTransformer(args.model_name)
        model_slug = slugify_model_name(args.model_name)
        test_cache = args.cache_dir / f"{model_slug}_test.npy"
        test_embeddings = encode_texts(
            test_texts,
            model_name=args.model_name,
            batch_size=args.batch_size,
            cache_path=test_cache,
            model=sbert_model,
        )

    run_rows = []
    best_seed42_predictions = {}
    for shot in args.shots:
        for seed in args.seeds:
            fewshot_df = sample_k_shot(train_df, shot=shot, seed=seed)
            y_train = fewshot_df["label"].to_numpy()
            train_texts = fewshot_df["text"].tolist()

            if args.method == "tfidf_logreg":
                acc, pred = evaluate_tfidf_logreg(train_texts, y_train, test_texts, y_test)
            else:
                train_embeddings = encode_texts(
                    train_texts,
                    model_name=args.model_name,
                    batch_size=args.batch_size,
                    model=sbert_model,
                )
                if args.method == "sbert_centroid":
                    acc, pred = evaluate_sbert_centroid(
                        train_embeddings,
                        y_train,
                        test_embeddings,
                        y_test,
                    )
                else:
                    acc, pred = evaluate_sbert_logreg(
                        train_embeddings,
                        y_train,
                        test_embeddings,
                        y_test,
                    )

            print(f"{args.method} shot={shot} seed={seed} accuracy={acc:.6f}")
            run_rows.append(
                {
                    "method": args.method,
                    "model_name": args.model_name if args.method.startswith("sbert") else "",
                    "shot": shot,
                    "seed": seed,
                    "accuracy": acc,
                }
            )
            if seed == 42:
                best_seed42_predictions[shot] = pred

    runs = pd.DataFrame(run_rows)
    summary = (
        runs.groupby(["method", "model_name", "shot"])["accuracy"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    seed42 = runs[runs["seed"] == 42][["method", "model_name", "shot", "accuracy"]]

    method_tag = args.method
    runs.to_csv(args.output_dir / f"task4_{method_tag}_runs.csv", index=False)
    summary.to_csv(args.output_dir / f"task4_{method_tag}_summary.csv", index=False)
    seed42.to_csv(args.output_dir / f"task4_{method_tag}_seed42.csv", index=False)

    for shot, pred in best_seed42_predictions.items():
        cm = confusion_matrix_dict(y_test, pred)
        cm.to_csv(args.output_dir / f"task4_{method_tag}_confusion_{shot}shot_seed42.csv")

    metadata = {
        "dataset": "AGNEWS",
        "train_examples": int(len(train_df)),
        "test_examples": int(len(test_df)),
        "label_names": LABEL_NAMES,
        "shots": args.shots,
        "seeds": args.seeds,
        "method": args.method,
        "model_name": args.model_name if args.method.startswith("sbert") else None,
    }
    (args.output_dir / f"task4_{method_tag}_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
