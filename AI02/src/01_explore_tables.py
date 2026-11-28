import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from config import DATA_DIR, TABLE_DIR, FIG_DIR
from utils import read_trace_csv, read_header, save_table, safe_numeric

TABLES = [
    "pai_job_table", "pai_task_table", "pai_instance_table",
    "pai_sensor_table", "pai_group_tag_table",
    "pai_machine_spec", "pai_machine_metric"
]

def count_rows_fast(csv_path: Path):
    # Windows/PyCharm 下也可用。对 1GB+ 文件会稍慢，但只运行一次。
    with open(csv_path, "rb") as f:
        return sum(1 for _ in f)

def main():
    rows = []
    for t in TABLES:
        csv_path = DATA_DIR / f"{t}.csv"
        header_path = DATA_DIR / f"{t}.header"
        cols = read_header(DATA_DIR, t)
        n = count_rows_fast(csv_path) if csv_path.exists() else 0
        rows.append({
            "table": t,
            "rows": n,
            "columns": len(cols),
            "size_MB": round(csv_path.stat().st_size / 1024 / 1024, 2) if csv_path.exists() else 0,
            "first_columns": ", ".join(cols[:10])
        })
    summary = pd.DataFrame(rows)
    save_table(summary, TABLE_DIR / "01_table_overview.csv")
    print(summary.to_string(index=False))

    # 读取 job/task/spec 进行基础探索，文件较小，直接读全量。
    job = read_trace_csv(DATA_DIR, "pai_job_table")
    task = read_trace_csv(DATA_DIR, "pai_task_table")
    spec = read_trace_csv(DATA_DIR, "pai_machine_spec")

    # 数值转换
    for df in [job, task]:
        for c in ["start_time", "end_time"]:
            if c in df.columns:
                df[c] = safe_numeric(df[c])
    for c in ["inst_num", "plan_cpu", "plan_mem", "plan_gpu", "start_time", "end_time"]:
        if c in task.columns:
            task[c] = safe_numeric(task[c])
    for c in ["cap_cpu", "cap_mem", "cap_gpu"]:
        if c in spec.columns:
            spec[c] = safe_numeric(spec[c])

    # 状态分布
    if "status" in job.columns:
        save_table(job["status"].value_counts(dropna=False).rename_axis("status").reset_index(name="count"),
                   TABLE_DIR / "01_job_status_distribution.csv")
    if "status" in task.columns:
        save_table(task["status"].value_counts(dropna=False).rename_axis("status").reset_index(name="count"),
                   TABLE_DIR / "01_task_status_distribution.csv")

    # 机器规格统计
    spec_summary = pd.DataFrame([{
        "num_machines": spec["machine"].nunique(),
        "total_cpu_cores": spec["cap_cpu"].sum(),
        "total_mem_GB": spec["cap_mem"].sum(),
        "total_gpu": spec["cap_gpu"].sum(),
        "gpu_type_count": spec["gpu_type"].nunique(),
        "gpu_types": ", ".join(sorted(spec["gpu_type"].dropna().astype(str).unique()))
    }])
    save_table(spec_summary, TABLE_DIR / "01_machine_spec_summary_highscore.csv")

    # 任务资源请求，注意 plan_cpu/plan_gpu 是百分比单位
    task_valid = task.copy()
    task_valid["req_cpu_total"] = task_valid["plan_cpu"] / 100.0 * task_valid["inst_num"]
    task_valid["req_gpu_total"] = task_valid["plan_gpu"] / 100.0 * task_valid["inst_num"]
    task_valid["req_mem_total"] = task_valid["plan_mem"] * task_valid["inst_num"]
    task_valid["task_duration"] = task_valid["end_time"] - task_valid["start_time"]
    desc = task_valid[["inst_num", "plan_cpu", "plan_mem", "plan_gpu",
                       "req_cpu_total", "req_gpu_total", "req_mem_total",
                       "task_duration"]].describe().T.reset_index().rename(columns={"index": "feature"})
    save_table(desc, TABLE_DIR / "01_task_resource_describe.csv")

    # 图1：任务到达量
    terminated = task_valid[(task_valid["status"] == "Terminated") & (task_valid["start_time"].notna())].copy()
    window = 600
    terminated["window_id"] = (terminated["start_time"] // window).astype(int)
    arrivals = terminated.groupby("window_id").size().reset_index(name="task_count").sort_values("window_id")
    plt.figure(figsize=(10, 5))
    plt.plot(arrivals["window_id"].head(1000), arrivals["task_count"].head(1000))
    plt.xlabel("window_id")
    plt.ylabel("task count")
    plt.title("Task Arrivals by 10-minute Window")
    plt.tight_layout()
    path = FIG_DIR / "01_task_arrivals.png"
    plt.savefig(path, dpi=160)
    print(f"[保存] {path}")
    plt.close()

    # 图2：GPU 请求分布
    plt.figure(figsize=(8, 5))
    plt.hist(terminated["req_gpu_total"].clip(0, terminated["req_gpu_total"].quantile(0.99)), bins=40)
    plt.xlabel("requested GPU")
    plt.ylabel("frequency")
    plt.title("Distribution of GPU Demand")
    plt.tight_layout()
    path = FIG_DIR / "02_gpu_demand_distribution.png"
    plt.savefig(path, dpi=160)
    print(f"[保存] {path}")
    plt.close()

    # 图3：任务运行时长分布
    dur = terminated["task_duration"]
    dur = dur[(dur > 0) & (dur <= dur.quantile(0.99))]
    plt.figure(figsize=(8, 5))
    plt.hist(dur, bins=40)
    plt.xlabel("task duration (seconds)")
    plt.ylabel("frequency")
    plt.title("Distribution of Task Duration")
    plt.tight_layout()
    path = FIG_DIR / "03_task_duration_distribution.png"
    plt.savefig(path, dpi=160)
    print(f"[保存] {path}")
    plt.close()

if __name__ == "__main__":
    main()
