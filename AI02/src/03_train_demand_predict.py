import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from config import PROCESSED_DIR, TABLE_DIR, FIG_DIR, RANDOM_STATE
from utils import save_table

TARGETS = ["cpu_demand", "gpu_demand", "mem_demand", "task_count"]
LOOKBACK = 6

def add_lag_features(load):
    df = load.copy()
    base_cols = ["cpu_demand", "gpu_demand", "mem_demand", "task_count", "job_count"]
    for col in base_cols:
        for lag in range(1, LOOKBACK + 1):
            df[f"{col}_lag{lag}"] = df[col].shift(lag)
        df[f"{col}_roll3_mean"] = df[col].shift(1).rolling(3).mean()
        df[f"{col}_roll6_mean"] = df[col].shift(1).rolling(6).mean()

    # 预测下一窗口
    for t in TARGETS:
        df[f"target_{t}"] = df[t].shift(-1)

    feature_cols = [
        c for c in df.columns
        if "_lag" in c or "_roll" in c
    ] + ["hour_sin", "hour_cos", "day"]

    target_cols = [f"target_{t}" for t in TARGETS]
    df = df.dropna(subset=feature_cols + target_cols).reset_index(drop=True)
    return df, feature_cols, target_cols

def metric_rows(y_true, y_pred, model_name, target_cols, data_set):
    rows = []
    for i, col in enumerate(target_cols):
        true = y_true[col].values
        pred = np.maximum(y_pred[:, i], 0)
        mse = mean_squared_error(true, pred)
        rows.append({
            "set": data_set,
            "model": model_name,
            "target": col.replace("target_", ""),
            "MAE": mean_absolute_error(true, pred),
            "MSE": mse,
            "RMSE": np.sqrt(mse),
            "R2": r2_score(true, pred),
        })
    return rows

def main():
    load = pd.read_csv(PROCESSED_DIR / "load_by_window.csv")
    df, feature_cols, target_cols = add_lag_features(load)

    n = len(df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    train = df.iloc[:train_end]
    val = df.iloc[train_end:val_end]
    test = df.iloc[val_end:]

    X_train, y_train = train[feature_cols], train[target_cols]
    X_val, y_val = val[feature_cols], val[target_cols]
    X_test, y_test = test[feature_cols], test[target_cols]

    # 基线1：Persistence，下一窗口等于当前窗口。由于 target 是 shift(-1)，当前值在原列中。
    baseline_val = val[TARGETS].values
    baseline_test = test[TARGETS].values

    # 基线2：过去3窗口均值
    ma3_cols = [f"{t}_roll3_mean" for t in TARGETS]
    ma3_val = val[ma3_cols].values
    ma3_test = test[ma3_cols].values

    rf = RandomForestRegressor(
        n_estimators=150,
        max_depth=14,
        min_samples_leaf=3,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    rf_val = rf.predict(X_val)
    rf_test = rf.predict(X_test)

    rows = []
    rows += metric_rows(y_val, baseline_val, "Persistence", target_cols, "val")
    rows += metric_rows(y_val, ma3_val, "MovingAverage3", target_cols, "val")
    rows += metric_rows(y_val, rf_val, "RandomForest", target_cols, "val")
    rows += metric_rows(y_test, baseline_test, "Persistence", target_cols, "test")
    rows += metric_rows(y_test, ma3_test, "MovingAverage3", target_cols, "test")
    rows += metric_rows(y_test, rf_test, "RandomForest", target_cols, "test")

    metrics = pd.DataFrame(rows)
    save_table(metrics, TABLE_DIR / "03_demand_prediction_metrics.csv")
    print(metrics.to_string(index=False))

    model_path = PROCESSED_DIR / "demand_predictor_random_forest.joblib"
    joblib.dump({"model": rf, "feature_cols": feature_cols, "target_cols": target_cols}, model_path)
    print(f"[保存] {model_path}")

    pred = pd.DataFrame({
        "window_id": test["window_id"].values + 1,
        "time_seconds": test["time_seconds"].values + 600,
    })

    for i, t in enumerate(TARGETS):
        # 下一窗口真实值
        pred[t] = y_test[f"target_{t}"].values
        # RandomForest 对下一窗口的预测值
        pred[f"pred_{t}"] = np.maximum(rf_test[:, i], 0)
        # Persistence：用当前窗口值预测下一窗口
        pred[f"baseline_{t}"] = baseline_test[:, i]
        # MovingAverage3：用过去3窗口平均预测下一窗口
        pred[f"ma3_{t}"] = ma3_test[:, i]
    out_path = PROCESSED_DIR / "predictions_test_demand.csv"
    pred.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[保存] {out_path}")

    # 预测图：GPU/CPU
    for t in ["gpu_demand", "cpu_demand", "task_count"]:
        plot_n = min(200, len(pred))
        plt.figure(figsize=(10, 5))
        plt.plot(pred["window_id"].iloc[:plot_n], pred[t].iloc[:plot_n], label="actual")
        plt.plot(pred["window_id"].iloc[:plot_n], pred[f"pred_{t}"].iloc[:plot_n], label="RandomForest")
        plt.plot(pred["window_id"].iloc[:plot_n], pred[f"baseline_{t}"].iloc[:plot_n], label="Persistence")
        plt.xlabel("window_id")
        plt.ylabel(t)
        plt.title(f"Actual vs Predicted: {t}")
        plt.legend()
        plt.tight_layout()
        path = FIG_DIR / f"06_prediction_{t}.png"
        plt.savefig(path, dpi=160)
        print(f"[保存] {path}")
        plt.close()

    # 特征重要性
    imp = pd.DataFrame({"feature": feature_cols, "importance": rf.feature_importances_}).sort_values(
        "importance", ascending=False
    )
    save_table(imp, TABLE_DIR / "03_demand_feature_importance.csv")

if __name__ == "__main__":
    main()
