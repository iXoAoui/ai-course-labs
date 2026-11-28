# -*- coding: utf-8 -*-
"""
网络异常事件类型预测实验模板
适合 PyCharm 运行。请把“第一个实验数据event.csv”和本文件放在同一个项目目录，或修改 CSV_PATH。

运行前安装：
pip install pandas numpy scikit-learn matplotlib joblib
"""

from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler, LabelEncoder, label_binarize
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    RocCurveDisplay,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from joblib import dump
from sklearn.metrics import balanced_accuracy_score, classification_report

# ========== 你主要改这里 ==========
BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "第一个实验数据event.csv"
OUT_DIR = BASE_DIR / "实验一输出"
TARGET_COL = "事件类型"
RANDOM_STATE = 42

# 第一次调通代码可改为 True，只跑前 5000 行；最终写报告必须用 False。
DEBUG_MODE = False
DEBUG_N_ROWS = 5000

# 原始数据中存在样本数很少的事件类型。
# 为保证 10-fold 交叉验证稳定，样本数 < 30 的类别优先回退到父级事件类型；
# 如果父级类别不存在，再合并为“少数类_其它”。
MIN_CLASS_COUNT_FOR_10_FOLD = 30

# 是否把“事件名称”作为特征。False 更严格；True 可能准确率很高，但要在报告中解释原因。
USE_EVENT_NAME = False

# 是否保存训练集/测试集文件。文件较大，默认保存。
SAVE_SPLITS = True

# 10 folds * 10 rounds 会重复训练很多次。最终报告建议 True。
RUN_REPEATED_CV = True
# ANN 在 100 次交叉验证中会比较慢。若报告需要 ANN 的鲁棒性结果，改为 True 后运行。
RUN_ANN_IN_REPEATED_CV = False

# 数据驱动保留的特征数。越大越慢；300 对入门实验通常够用。
FEATURE_K = 300

DIR_QUALITY = OUT_DIR / "01_数据质量与清洗"
DIR_SPLIT = OUT_DIR / "02_训练测试集划分"
DIR_FEATURE = OUT_DIR / "03_参数提取与特征选择"
DIR_HOLDOUT = OUT_DIR / "04_固定测试集效果评估"
DIR_ROC = OUT_DIR / "05_ROC_AUC分析"
DIR_CV = OUT_DIR / "06_十折十轮鲁棒性"
DIR_MODEL = OUT_DIR / "07_模型与编码器"
DIR_SUMMARY = OUT_DIR / "00_报告汇总"


def prepare_output_dirs():
    for d in [
        OUT_DIR,
        DIR_QUALITY,
        DIR_SPLIT,
        DIR_FEATURE,
        DIR_HOLDOUT,
        DIR_ROC,
        DIR_CV,
        DIR_MODEL,
        DIR_SUMMARY,
    ]:
        d.mkdir(parents=True, exist_ok=True)
# ==================================


def make_ohe():
    """兼容不同版本 scikit-learn 的 OneHotEncoder。"""
    try:
        return OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore")


def normalize_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """把常见的空值写法统一成 NaN。unknown 有时是安全设备的真实字段值，这里保留。"""
    df = df.copy()
    missing_tokens = ["", " ", "NULL", "null", "None", "none", "nan", "NaN"]
    return df.replace(missing_tokens, np.nan)


def standardize_protocol_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    协议字段标准化：
    1. unknown 保留为一种状态，不当成缺失值；
    2. 网络应用协议中的 0 不作为数值处理，而改成明确的类别名。
    """
    df = df.copy()

    protocol_cols = ["网络协议", "网络应用协议"]

    for col in protocol_cols:
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip()

    if "网络应用协议" in df.columns:
        df["网络应用协议"] = df["网络应用协议"].replace({
            "0": "无应用层协议_0"
        })

    return df


def save_column_quality_report(df: pd.DataFrame, out_dir: Path, filename="column_quality_report.csv"):
    """
    输出列质量报告：
    - 缺失率
    - 0 的比例
    - 唯一值数量
    - 是否全空
    - 是否全 0
    - 是否高缺失
    - 是否高比例 0
    """
    rows = []

    for col in df.columns:
        s = df[col]
        missing_rate = s.isna().mean()

        non_null = s.dropna().astype(str).str.strip()
        if len(non_null) == 0:
            zero_rate = np.nan
        else:
            zero_rate = (non_null == "0").mean()

        rows.append({
            "列名": col,
            "缺失率": missing_rate,
            "0比例": zero_rate,
            "唯一值数量": s.nunique(dropna=False),
            "是否全空": missing_rate == 1,
            "是否全0": zero_rate == 1 if not pd.isna(zero_rate) else False,
            "是否缺失率超过95%": missing_rate > 0.95,
            "是否0比例超过99%": zero_rate > 0.99 if not pd.isna(zero_rate) else False,
        })

    pd.DataFrame(rows).to_csv(
        out_dir / filename,
        index=False,
        encoding="utf-8-sig"
    )


def save_protocol_report(df: pd.DataFrame, out_dir: Path):
    """
    输出网络协议和网络应用协议的取值分布及交叉表，
    用于分析 unknown 和 0 的含义。
    """
    for col in ["网络协议", "网络应用协议"]:
        if col in df.columns:
            counts = df[col].fillna("缺失").value_counts(dropna=False)
            counts.to_csv(
                out_dir / f"{col}_value_counts.csv",
                encoding="utf-8-sig"
            )

    if "网络协议" in df.columns and "网络应用协议" in df.columns:
        cross = pd.crosstab(
            df["网络协议"].fillna("缺失"),
            df["网络应用协议"].fillna("缺失")
        )
        cross.to_csv(
            out_dir / "网络协议_网络应用协议_交叉表.csv",
            encoding="utf-8-sig"
        )


def ip_prefix(ip, n=2):
    """提取 IP 前 n 段，例如 10.141.4.116 -> 10.141。异常值返回 NaN。"""
    if pd.isna(ip):
        return np.nan
    parts = str(ip).strip().split(".")
    if len(parts) >= n and all(p.isdigit() for p in parts[:n]):
        return ".".join(parts[:n])
    return np.nan


def is_private_ip(ip):
    """粗略判断内网地址：10.*, 172.16-31.*, 192.168.*。"""
    if pd.isna(ip):
        return np.nan
    parts = str(ip).strip().split(".")
    if len(parts) < 2 or not all(p.isdigit() for p in parts[:2]):
        return np.nan
    a, b = int(parts[0]), int(parts[1])
    private = (a == 10) or (a == 192 and b == 168) or (a == 172 and 16 <= b <= 31)
    return int(private)


def add_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """参数提取：从时间、IP、端口中提取更适合建模的新字段。"""
    df = df.copy()

    # 端口/流量字段转数值
    numeric_candidates = ["源端口", "目的端口", "发送流量", "接收流量", "源转换端口", "目的转换端口"]
    for col in numeric_candidates:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[f"{col}_是否常用端口"] = np.where(df[col].notna(), (df[col] < 1024).astype(int), np.nan)

    # 时间特征
    time_cols = ["事件接收时间", "事件产生时间"]
    parsed_times = {}
    for col in time_cols:
        if col in df.columns:
            t = pd.to_datetime(df[col], errors="coerce")
            parsed_times[col] = t
            df[f"{col}_小时"] = t.dt.hour
            df[f"{col}_星期"] = t.dt.dayofweek
            df[f"{col}_是否周末"] = t.dt.dayofweek.isin([5, 6]).astype("float")

    if "事件接收时间" in parsed_times and "事件产生时间" in parsed_times:
        receive_time = parsed_times["事件接收时间"]
        produce_time = parsed_times["事件产生时间"]

        diff = receive_time - produce_time
        df["接收_产生_时间差秒"] = diff.dt.total_seconds()

        # 不准确时间标志：产生时间是否异常落在 1970 年
        df["事件产生时间是否1970异常"] = (
                produce_time.dt.year == 1970
        ).astype("float")

        # 不准确时间标志：接收时间早于产生时间
        df["接收时间早于产生时间标志"] = (
                df["接收_产生_时间差秒"] < 0
        ).astype("float")

        # 不准确时间标志：时间差超过 7 天，认为异常偏大
        df["接收产生时间差过大标志"] = (
                df["接收_产生_时间差秒"] > 7 * 24 * 3600
        ).astype("float")

        # 对明显不合理的时间差，不删除行，只把该数值置为空
        invalid_diff = (
                (df["接收_产生_时间差秒"] < 0) |
                (df["接收_产生_时间差秒"] > 7 * 24 * 3600)
        )
        df.loc[invalid_diff, "接收_产生_时间差秒"] = np.nan

    # IP 特征：不要直接把高基数 IP 全部 one-hot，先抽取网段和是否内网
    ip_cols = ["源IP地址", "目的IP地址", "设备IP地址", "采集器IP地址"]
    for col in ip_cols:
        if col in df.columns:
            df[f"{col}_前2段"] = df[col].map(lambda x: ip_prefix(x, 2))
            df[f"{col}_是否内网"] = df[col].map(is_private_ip)

    return df


def add_aggregation_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    aggregation：把两个或多个字段组合成新字段。
    """
    df = df.copy()

    if "发送流量" in df.columns and "接收流量" in df.columns:
        send = pd.to_numeric(df["发送流量"], errors="coerce")
        recv = pd.to_numeric(df["接收流量"], errors="coerce")

        df["总流量"] = send.fillna(0) + recv.fillna(0)
        df["收发流量差"] = recv.fillna(0) - send.fillna(0)
        df["接收流量占比"] = recv.fillna(0) / (df["总流量"] + 1)

    if "源端口" in df.columns and "目的端口" in df.columns:
        src_port = pd.to_numeric(df["源端口"], errors="coerce")
        dst_port = pd.to_numeric(df["目的端口"], errors="coerce")
        df["源目的端口差"] = (src_port - dst_port).abs()

    if "源IP地址_是否内网" in df.columns and "目的IP地址_是否内网" in df.columns:
        df["源和目的是否同为内网"] = (
            (df["源IP地址_是否内网"] == 1) &
            (df["目的IP地址_是否内网"] == 1)
        ).astype(int)

    return df


def filter_invalid_rows(df: pd.DataFrame):
    """
    filtration：删除明显不合理的行。
    只删除确定错误的数据，不删除 unknown、0 这类可能有业务含义的值。
    """
    df = df.copy()
    before = len(df)

    # 端口范围应在 0~65535
    for col in ["源端口", "目的端口", "源转换端口", "目的转换端口"]:
        if col in df.columns:
            port = pd.to_numeric(df[col], errors="coerce")
            df = df[port.isna() | ((port >= 0) & (port <= 65535))]

    # 流量不能为负
    for col in ["发送流量", "接收流量"]:
        if col in df.columns:
            traffic = pd.to_numeric(df[col], errors="coerce")
            df = df[traffic.isna() | (traffic >= 0)]

    deleted = before - len(df)
    return df.reset_index(drop=True), deleted


def clean_data(raw: pd.DataFrame):
    """数据清洗，返回清洗后的 df 和清洗报告。"""
    report = {}
    df = raw.copy()
    report["原始行数"] = len(df)
    report["原始列数"] = df.shape[1]

    df = normalize_missing_values(df)
    df = standardize_protocol_columns(df)

    # 删除完全重复行
    duplicate_count = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    report["删除重复行数"] = duplicate_count
    report["删除重复后行数"] = len(df)

    # 删除目标为空的行
    before = len(df)
    df = df[df[TARGET_COL].notna()].reset_index(drop=True)
    report["删除目标为空行数"] = before - len(df)

    # 删除全空列、常量列、缺失率过高列
    missing_rate = df.isna().mean()
    nunique = df.nunique(dropna=False)
    all_missing_cols = missing_rate[missing_rate == 1].index.tolist()
    constant_cols = nunique[nunique <= 1].index.tolist()
    high_missing_cols = missing_rate[missing_rate > 0.95].index.tolist()

    drop_cols = sorted(set(all_missing_cols + constant_cols + high_missing_cols) - {TARGET_COL})
    df = df.drop(columns=drop_cols, errors="ignore")

    report["删除列"] = "；".join(drop_cols)
    report["清洗后行数"] = len(df)
    report["清洗后列数"] = df.shape[1]
    return df, report


def get_parent_event_type(label: str):
    """把 /攻击入侵/后门攻击 转成 /攻击入侵。"""
    if pd.isna(label):
        return label

    parts = str(label).strip("/").split("/")
    if len(parts) >= 2:
        return "/" + parts[0]

    return label


def merge_rare_classes(y: pd.Series, min_count: int) -> pd.Series:
    """
    极少数类别处理：
    优先把样本量不足的子类回退到父类；
    如果父类不存在，再合并为“少数类_其它”。
    """
    counts = y.value_counts()
    y_new = y.copy()

    for cls, cnt in counts.items():
        if cnt < min_count:
            parent = get_parent_event_type(cls)

            if parent in counts.index and parent != cls:
                y_new.loc[y == cls] = parent
            else:
                y_new.loc[y == cls] = "少数类_其它"

    return y_new


def choose_features(df: pd.DataFrame):
    """选择 X，并自动区分数值列/类别列。"""
    drop_for_x = [TARGET_COL]

    # 原始日志、请求内容、摘要通常太长，初学实验先不使用，避免维度爆炸。
    heavy_text_cols = ["事件原始内容", "请求内容", "事件内容摘要"]
    drop_for_x += [c for c in heavy_text_cols if c in df.columns]

    if not USE_EVENT_NAME and "事件名称" in df.columns:
        drop_for_x.append("事件名称")

    X = df.drop(columns=drop_for_x, errors="ignore").copy()

    # 删除高基数原始字段：例如完整 IP、完整时间戳等；保留我们抽取出来的网段/小时等字段。
    max_unique_for_category = 500
    for col in list(X.columns):
        if X[col].dtype == "object" and X[col].nunique(dropna=True) > max_unique_for_category:
            X = X.drop(columns=[col])

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    return X, numeric_cols, categorical_cols


def build_preprocessor(numeric_cols, categorical_cols):
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", MinMaxScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="缺失")),
        ("onehot", make_ohe()),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, numeric_cols),
        ("cat", categorical_pipe, categorical_cols),
    ])


def sparse_to_dense_if_needed(X):
    return X.toarray() if hasattr(X, "toarray") else X


def evaluate_model(model, X_test, y_test, all_label_ids, model_name):
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    balanced_acc = balanced_accuracy_score(y_test, y_pred)
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )

    auc_macro = np.nan
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X_test)
            auc_macro = roc_auc_score(
                y_test,
                proba,
                labels=all_label_ids,
                multi_class="ovr",
                average="macro",
            )
        except Exception as e:
            print(f"{model_name} 的 AUC 计算失败：{e}")

    return {
        "model": model_name,
        "accuracy": acc,
        "balanced_accuracy": balanced_acc,
        "precision_macro": p_macro,
        "recall_macro": r_macro,
        "f1_macro": f1_macro,
        "precision_weighted": p_weighted,
        "recall_weighted": r_weighted,
        "f1_weighted": f1_weighted,
        "auc_macro_ovr": auc_macro,
    }


def main():
    prepare_output_dirs()

    if not CSV_PATH.exists():
        raise FileNotFoundError(f"找不到数据文件：{CSV_PATH.resolve()}。请把 CSV 放到项目目录，或修改 CSV_PATH。")

    # 1. 读取数据：本数据不是 UTF-8，需要 GB18030
    raw = pd.read_csv(CSV_PATH, encoding="gb18030", encoding_errors="replace", low_memory=False)
    if DEBUG_MODE:
        raw = raw.head(DEBUG_N_ROWS).copy()
        print(f"当前是 DEBUG_MODE，只使用前 {len(raw)} 行。最终报告请改为 DEBUG_MODE=False。")

    save_column_quality_report(raw, DIR_QUALITY, "raw_column_quality_report.csv")

    # 2. 清洗
    df, clean_report = clean_data(raw)
    save_column_quality_report(df, DIR_QUALITY, "cleaned_column_quality_report.csv")
    save_protocol_report(df, DIR_QUALITY)

    # 3. 参数提取/特征工程
    df = add_feature_engineering(df)
    df = add_aggregation_features(df)

    df, invalid_row_count = filter_invalid_rows(df)
    clean_report["删除明显无效行数"] = invalid_row_count
    clean_report["过滤明显无效行后行数"] = len(df)
    clean_report["最终建模列数_含标签"] = df.shape[1]

    class_counts_before = df[TARGET_COL].value_counts()

    # 4. 合并极少数类别，保证 10-fold 稳定
    df[TARGET_COL] = merge_rare_classes(df[TARGET_COL], MIN_CLASS_COUNT_FOR_10_FOLD)
    class_counts_after = df[TARGET_COL].value_counts()

    if class_counts_after.min() < 10:
        raise ValueError("合并后仍有类别样本数小于 10，请提高 MIN_CLASS_COUNT_FOR_10_FOLD。")

    # 保存清洗报告和类别分布
    pd.DataFrame([clean_report]).to_csv(DIR_QUALITY / "clean_report.csv", index=False, encoding="utf-8-sig")
    class_counts_before.to_csv(DIR_QUALITY / "class_counts_before_merge.csv", encoding="utf-8-sig")
    class_counts_after.to_csv(DIR_QUALITY / "class_counts_after_merge.csv", encoding="utf-8-sig")

    # 5. 划分 X/y
    X, numeric_cols, categorical_cols = choose_features(df)
    y_text = df[TARGET_COL].copy()

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_text)
    all_label_ids = np.arange(len(label_encoder.classes_))

    label_map = pd.DataFrame({
        "label_id": all_label_ids,
        "事件类型": label_encoder.classes_
    })
    label_map.to_csv(DIR_SPLIT / "label_mapping.csv", index=False, encoding="utf-8-sig")

    # 训练集 2/3，测试集 1/3，stratify 保持类别比例
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=1/3,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    if SAVE_SPLITS:
        train_out = X_train.copy()
        train_out[TARGET_COL] = label_encoder.inverse_transform(y_train)
        test_out = X_test.copy()
        test_out[TARGET_COL] = label_encoder.inverse_transform(y_test)
        test_without_label = X_test.copy()
        train_out.to_csv(DIR_SPLIT / "train_2_3_with_label.csv", index=False, encoding="utf-8-sig")
        test_out.to_csv(DIR_SPLIT / "test_1_3_with_label_for_checking.csv", index=False, encoding="utf-8-sig")
        test_without_label.to_csv(DIR_SPLIT / "test_1_3_without_label_for_prediction.csv", index=False, encoding="utf-8-sig")

    # 6. 预处理 + 数据驱动特征选择，只在训练集 fit，避免数据泄露
    preprocessor = build_preprocessor(numeric_cols, categorical_cols)
    X_train_pre = preprocessor.fit_transform(X_train)
    X_test_pre = preprocessor.transform(X_test)

    k = min(FEATURE_K, X_train_pre.shape[1])
    selector = SelectKBest(score_func=chi2, k=k)
    X_train_sel = selector.fit_transform(X_train_pre, y_train)
    X_test_sel = selector.transform(X_test_pre)

    # 输出数据驱动选出的 Top 特征
    feature_names = preprocessor.get_feature_names_out()
    selected_idx = selector.get_support(indices=True)
    selected_scores = selector.scores_[selected_idx]
    top_features = pd.DataFrame({
        "feature": feature_names[selected_idx],
        "chi2_score": selected_scores,
    }).sort_values("chi2_score", ascending=False)
    top_features.to_csv(DIR_FEATURE / "top_selected_features.csv", index=False, encoding="utf-8-sig")

    # 7. 训练预测模型
    models = {
        "NaiveBayes_MultinomialNB": MultinomialNB(),
        "DecisionTree_DecisionTreeClassifier": DecisionTreeClassifier(
            max_depth=20,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "ANN_MLPClassifier": MLPClassifier(
            hidden_layer_sizes=(64,),
            activation="relu",
            solver="adam",
            batch_size=2048,
            learning_rate_init=0.001,
            max_iter=80,
            early_stopping=True,
            random_state=RANDOM_STATE,
        ),
    }

    metrics = []
    fitted_models = {}

    majority_class = pd.Series(y_train).mode()[0]
    majority_pred = np.full_like(y_test, majority_class)

    baseline_p_macro, baseline_r_macro, baseline_f1_macro, _ = precision_recall_fscore_support(
        y_test,
        majority_pred,
        average="macro",
        zero_division=0
    )

    baseline_p_weighted, baseline_r_weighted, baseline_f1_weighted, _ = precision_recall_fscore_support(
        y_test,
        majority_pred,
        average="weighted",
        zero_division=0
    )

    metrics.append({
        "model": "MajorityClass_Baseline",
        "accuracy": accuracy_score(y_test, majority_pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, majority_pred),
        "precision_macro": baseline_p_macro,
        "recall_macro": baseline_r_macro,
        "f1_macro": baseline_f1_macro,
        "precision_weighted": baseline_p_weighted,
        "recall_weighted": baseline_r_weighted,
        "f1_weighted": baseline_f1_weighted,
        "auc_macro_ovr": np.nan,
    })

    for name, model in models.items():
        print(f"正在训练：{name}")

        if name.startswith("ANN"):
            model.fit(sparse_to_dense_if_needed(X_train_sel), y_train)
            metrics.append(evaluate_model(model, sparse_to_dense_if_needed(X_test_sel), y_test, all_label_ids, name))
        else:
            model.fit(X_train_sel, y_train)
            metrics.append(evaluate_model(model, X_test_sel, y_test, all_label_ids, name))
        fitted_models[name] = model
        dump(model, DIR_MODEL / f"{name}.joblib")

    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(DIR_HOLDOUT / "holdout_test_metrics.csv", index=False, encoding="utf-8-sig")
    print("\n===== 训练集 2/3、测试集 1/3 的最终测试结果 =====")
    print(metrics_df.to_string(index=False))

    # 保存预处理器、选择器、标签编码器，方便复现实验
    dump(preprocessor, DIR_MODEL / "preprocessor.joblib")
    dump(selector, DIR_MODEL / "feature_selector.joblib")
    dump(label_encoder, DIR_MODEL / "label_encoder.joblib")

    # 8. 混淆矩阵：以最终准确率最高的模型为例
    best_row = metrics_df[metrics_df["model"] != "MajorityClass_Baseline"].sort_values(
        "accuracy",
        ascending=False
    ).iloc[0]
    best_name = best_row["model"]
    best_model = fitted_models[best_name]
    if best_name.startswith("ANN"):
        y_pred_best = best_model.predict(sparse_to_dense_if_needed(X_test_sel))
    else:
        y_pred_best = best_model.predict(X_test_sel)

    report_df = pd.DataFrame(
        classification_report(
            y_test,
            y_pred_best,
            labels=all_label_ids,
            target_names=label_encoder.classes_,
            output_dict=True,
            zero_division=0
        )
    ).T

    report_df.to_csv(
        DIR_HOLDOUT / "classification_report_best_model.csv",
        encoding="utf-8-sig"
    )

    cm = confusion_matrix(y_test, y_pred_best, labels=all_label_ids)
    fig, ax = plt.subplots(figsize=(12, 10))
    ConfusionMatrixDisplay(cm, display_labels=all_label_ids).plot(
        ax=ax, xticks_rotation=90, values_format="d", colorbar=False
    )
    ax.set_title(f"Confusion Matrix - {best_name}")
    plt.tight_layout()
    plt.savefig(DIR_HOLDOUT / "confusion_matrix_best_model.png", dpi=200)
    plt.close()

    # 9. ROC 曲线：类别很多，只画样本最多的前 5 个类别，AUC 表中已给 macro-ovr
    if hasattr(best_model, "predict_proba"):
        try:
            if best_name.startswith("ANN"):
                proba = best_model.predict_proba(sparse_to_dense_if_needed(X_test_sel))
            else:
                proba = best_model.predict_proba(X_test_sel)

            per_class_auc_rows = []

            for label_id in all_label_ids:
                y_true_binary = (y_test == label_id).astype(int)
                try:
                    auc_i = roc_auc_score(y_true_binary, proba[:, label_id])
                except Exception:
                    auc_i = np.nan

                per_class_auc_rows.append({
                    "label_id": label_id,
                    "事件类型": label_encoder.classes_[label_id],
                    "auc_ovr": auc_i,
                })

            pd.DataFrame(per_class_auc_rows).to_csv(
                DIR_ROC / "per_class_auc_best_model.csv",
                index=False,
                encoding="utf-8-sig"
            )

            top5_labels = pd.Series(y_train).value_counts().head(5).index.tolist()
            y_test_bin = label_binarize(y_test, classes=all_label_ids)
            fig, ax = plt.subplots(figsize=(9, 7))

            for label_id in top5_labels:
                RocCurveDisplay.from_predictions(
                    y_test_bin[:, label_id],
                    proba[:, label_id],
                    name=label_encoder.classes_[label_id],
                    ax=ax,
                    linewidth=2,
                )

            # 加一条随机猜测基准线，避免图像看起来像空白
            ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1, label="随机猜测")

            ax.set_title(f"One-vs-Rest ROC - {best_name}")
            ax.legend(loc="lower right", fontsize=9)
            plt.tight_layout()
            plt.savefig(DIR_ROC / "roc_curve_top5_best_model.png", dpi=200)
            plt.close()

            # 额外保存一个局部放大版，便于观察接近左上角的曲线
            fig, ax = plt.subplots(figsize=(9, 7))

            for label_id in top5_labels:
                RocCurveDisplay.from_predictions(
                    y_test_bin[:, label_id],
                    proba[:, label_id],
                    name=label_encoder.classes_[label_id],
                    ax=ax,
                    linewidth=2,
                )

            ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1, label="随机猜测")
            ax.set_xlim(-0.001, 0.05)
            ax.set_ylim(0.95, 1.001)
            ax.set_title(f"One-vs-Rest ROC Zoom - {best_name}")
            ax.legend(loc="lower right", fontsize=9)
            plt.tight_layout()
            plt.savefig(DIR_ROC / "roc_curve_top5_best_model_zoom.png", dpi=200)
            plt.close()
        except Exception as e:
            print(f"ROC 曲线绘制失败：{e}")

    # 10. 鲁棒性：10 folds * 10 rounds
    if RUN_REPEATED_CV:
        print("\n开始 RepeatedStratifiedKFold: 10 folds * 10 rounds。")
        cv_models = {
            "NaiveBayes_MultinomialNB": MultinomialNB(),
            "DecisionTree_DecisionTreeClassifier": DecisionTreeClassifier(
                max_depth=20,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        }
        if RUN_ANN_IN_REPEATED_CV:
            cv_models["ANN_MLPClassifier"] = MLPClassifier(
                hidden_layer_sizes=(64,),
                activation="relu",
                max_iter=80,
                early_stopping=True,
                random_state=RANDOM_STATE,
            )

        rkf = RepeatedStratifiedKFold(
            n_splits=10,
            n_repeats=10,
            random_state=RANDOM_STATE,
        )
        cv_rows = []
        X_all = X.reset_index(drop=True)
        y_all = y
        for fold_id, (tr_idx, va_idx) in enumerate(rkf.split(X_all, y_all), start=1):
            X_tr, X_va = X_all.iloc[tr_idx], X_all.iloc[va_idx]
            y_tr, y_va = y_all[tr_idx], y_all[va_idx]

            pre = build_preprocessor(numeric_cols, categorical_cols)
            X_tr_pre = pre.fit_transform(X_tr)
            X_va_pre = pre.transform(X_va)
            k_fold = min(FEATURE_K, X_tr_pre.shape[1])
            sel = SelectKBest(score_func=chi2, k=k_fold)
            X_tr_sel = sel.fit_transform(X_tr_pre, y_tr)
            X_va_sel = sel.transform(X_va_pre)

            for name, model in cv_models.items():
                if name.startswith("ANN"):
                    model.fit(sparse_to_dense_if_needed(X_tr_sel), y_tr)
                    row = evaluate_model(model, sparse_to_dense_if_needed(X_va_sel), y_va, all_label_ids, name)
                else:
                    model.fit(X_tr_sel, y_tr)
                    row = evaluate_model(model, X_va_sel, y_va, all_label_ids, name)
                row["fold_id"] = fold_id
                cv_rows.append(row)

            if fold_id % 10 == 0:
                print(f"已完成 {fold_id}/100 个 fold")

        cv_df = pd.DataFrame(cv_rows)
        cv_df.to_csv(DIR_CV / "repeated_10fold_10round_each_fold.csv", index=False, encoding="utf-8-sig")
        summary = cv_df.groupby("model").agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            balanced_accuracy_std=("balanced_accuracy", "std"),
            f1_macro_mean=("f1_macro", "mean"),
            f1_macro_std=("f1_macro", "std"),
            auc_macro_ovr_mean=("auc_macro_ovr", "mean"),
            auc_macro_ovr_std=("auc_macro_ovr", "std"),
        ).reset_index()
        summary.to_csv(DIR_CV / "repeated_10fold_10round_summary.csv", index=False, encoding="utf-8-sig")
        print("\n===== 10 folds * 10 rounds 鲁棒性汇总 =====")
        print(summary.to_string(index=False))

    summary_lines = []

    summary_lines.append("人工智能实验一：网络异常事件类型预测")
    summary_lines.append("=" * 40)
    summary_lines.append(f"原始数据行数：{clean_report.get('原始行数')}")
    summary_lines.append(f"原始数据列数：{clean_report.get('原始列数')}")
    summary_lines.append(f"删除重复行数：{clean_report.get('删除重复行数')}")
    summary_lines.append(f"清洗后行数：{clean_report.get('清洗后行数')}")
    summary_lines.append(f"过滤明显无效行后行数：{clean_report.get('过滤明显无效行后行数')}")
    summary_lines.append(f"最终建模列数（含标签）：{clean_report.get('最终建模列数_含标签')}")
    summary_lines.append(f"训练集比例：2/3")
    summary_lines.append(f"测试集比例：1/3")
    summary_lines.append(f"特征选择方法：SelectKBest + chi2")
    summary_lines.append(f"保留特征数：{k}")
    summary_lines.append("")
    summary_lines.append("固定测试集模型评价：")
    summary_lines.append(metrics_df.to_string(index=False))
    summary_lines.append("")
    summary_lines.append(f"最佳模型：{best_name}")

    if RUN_REPEATED_CV and "summary" in locals():
        summary_lines.append("")
        summary_lines.append("10 folds * 10 rounds 鲁棒性汇总：")
        summary_lines.append(summary.to_string(index=False))

    with open(DIR_SUMMARY / "report_summary.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines))

    print(f"\n全部输出已保存到：{OUT_DIR.resolve()}")
    print("报告中不要手写/猜测结果，请复制输出 CSV 里的真实数值。")


if __name__ == "__main__":
    main()
