from pathlib import Path
import pandas as pd
import numpy as np

def read_header(data_dir: Path, table_name: str):
    """读取 .header 文件中的列名。"""
    header_path = data_dir / f"{table_name}.header"
    if not header_path.exists():
        raise FileNotFoundError(f"找不到表头文件：{header_path}")
    text = header_path.read_text(encoding="utf-8").strip()
    cols = [c.strip() for c in text.replace("\n", ",").split(",") if c.strip()]
    return cols

def read_trace_csv(data_dir: Path, table_name: str, usecols=None, nrows=None, chunksize=None):
    """
    读取阿里 cluster trace CSV。
    数据集中通常 csv 无表头，所以使用 .header 文件作为列名。
    """
    csv_path = data_dir / f"{table_name}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"找不到数据文件：{csv_path}。请先下载并解压 {table_name}.tar.gz")
    cols = read_header(data_dir, table_name)
    return pd.read_csv(
        csv_path,
        names=cols,
        usecols=usecols,
        nrows=nrows,
        chunksize=chunksize,
        low_memory=False
    )

def save_table(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"[保存] {path}")

def safe_numeric(s):
    return pd.to_numeric(s, errors="coerce")
