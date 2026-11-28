from pathlib import Path
import pandas as pd
from config import DATA_DIR, TABLE_DIR
from utils import read_header, save_table

tables = [
    "pai_job_table",
    "pai_task_table",
    "pai_instance_table",
    "pai_sensor_table",
    "pai_group_tag_table",
    "pai_machine_spec",
    "pai_machine_metric",
]

def main():
    print("数据目录：", DATA_DIR)
    rows = []
    for t in tables:
        header_file = DATA_DIR / f"{t}.header"
        csv_file = DATA_DIR / f"{t}.csv"
        tar_file = DATA_DIR / f"{t}.tar.gz"
        cols = []
        if header_file.exists():
            try:
                cols = read_header(DATA_DIR, t)
            except Exception:
                cols = []
        rows.append({
            "table": t,
            "header_exists": header_file.exists(),
            "csv_exists": csv_file.exists(),
            "tar_gz_exists": tar_file.exists(),
            "csv_size_MB": round(csv_file.stat().st_size / 1024 / 1024, 2) if csv_file.exists() else 0,
            "num_columns": len(cols),
            "columns": ", ".join(cols[:12]) + (" ..." if len(cols) > 12 else "")
        })
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    save_table(df, TABLE_DIR / "00_data_file_check.csv")

    missing_csv = df.loc[~df["csv_exists"], "table"].tolist()
    if missing_csv:
        print("\n[提醒] 这些 csv 不存在：")
        for t in missing_csv:
            print(" -", t + ".csv")
        print("\n请下载对应 .tar.gz 并解压到 DATA_DIR。只有 .header 文件不能完成实验。")
    else:
        print("\n数据文件齐全，可以继续运行 01_build_timeseries.py")

if __name__ == "__main__":
    main()
