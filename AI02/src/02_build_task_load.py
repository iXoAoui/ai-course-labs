import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from config import DATA_DIR, PROCESSED_DIR, TABLE_DIR, FIG_DIR
from utils import read_trace_csv, save_table, safe_numeric

WINDOW = 600  # 10分钟窗口；可在报告中说明，也可以改为 1800 或 3600 做对比

def main():
    print("读取 job/task/machine_spec ...")
    job = read_trace_csv(DATA_DIR, "pai_job_table")
    task = read_trace_csv(DATA_DIR, "pai_task_table")
    spec = read_trace_csv(DATA_DIR, "pai_machine_spec")

    for c in ["start_time", "end_time"]:
        job[c] = safe_numeric(job[c])
        task[c] = safe_numeric(task[c])
    for c in ["inst_num", "plan_cpu", "plan_mem", "plan_gpu"]:
        task[c] = safe_numeric(task[c])
    missing_plan_gpu_before_fill = int(task["plan_gpu"].isna().sum())
    task["plan_gpu"] = task["plan_gpu"].fillna(0)
    for c in ["cap_cpu", "cap_mem", "cap_gpu"]:
        spec[c] = safe_numeric(spec[c])

    raw_job_n = len(job)
    raw_task_n = len(task)

    # 只保留正常完成记录，避免失败任务影响运行时长和负载需求统计
    job = job[(job["status"] == "Terminated") & job["start_time"].notna() & job["end_time"].notna()].copy()
    task = task[(task["status"] == "Terminated") & task["start_time"].notna() & task["end_time"].notna()].copy()

    job["job_duration"] = job["end_time"] - job["start_time"]
    task["task_duration"] = task["end_time"] - task["start_time"]
    job = job[job["job_duration"] > 0].copy()
    task = task[task["task_duration"] > 0].copy()

    # 单位转换：plan_cpu=600 表示 6 vCPU；plan_gpu=50 表示 0.5 GPU
    task["inst_num"] = task["inst_num"].fillna(1).clip(lower=1).round().astype(int)
    task["req_cpu_per_inst"] = task["plan_cpu"] / 100.0
    task["req_gpu_per_inst"] = task["plan_gpu"] / 100.0
    task["req_mem_per_inst"] = task["plan_mem"]
    task["req_cpu_total"] = task["req_cpu_per_inst"] * task["inst_num"]
    task["req_gpu_total"] = task["req_gpu_per_inst"] * task["inst_num"]
    task["req_mem_total"] = task["req_mem_per_inst"] * task["inst_num"]

    # 合并 job，以 job.start_time 作为提交时间，task.start_time 作为启动时间
    df = task.merge(
        job[["job_name", "inst_id", "user", "start_time", "end_time", "job_duration"]],
        on="job_name",
        how="inner",
        suffixes=("_task", "_job")
    )
    df["submit_time"] = df["start_time_job"]
    df["launch_time"] = df["start_time_task"]
    df["finish_time"] = df["end_time_task"]
    df["wait_time"] = df["launch_time"] - df["submit_time"]
    df["run_time"] = df["finish_time"] - df["launch_time"]

    before_filter = len(df)
    df = df[
        (df["wait_time"] >= 0) &
        (df["run_time"] > 0) &
        (df["req_cpu_per_inst"] >= 0) &
        (df["req_gpu_per_inst"] >= 0) &
        (df["req_mem_per_inst"] >= 0)
    ].copy()

    # 过滤明显无法放进任一机器的单实例任务，调度仿真时必须能找到机器
    max_cpu = spec["cap_cpu"].max()
    max_mem = spec["cap_mem"].max()
    max_gpu = spec["cap_gpu"].max()
    df["can_fit_one_machine"] = (
        (df["req_cpu_per_inst"] <= max_cpu) &
        (df["req_mem_per_inst"] <= max_mem) &
        (df["req_gpu_per_inst"] <= max_gpu)
    )

    clean_summary = pd.DataFrame([{
        "raw_job_rows": raw_job_n,
        "raw_task_rows": raw_task_n,
        "terminated_valid_job_rows": len(job),
        "terminated_valid_task_rows": len(task),
        "merged_rows_before_filter": before_filter,
        "clean_task_rows": len(df),
        "can_fit_one_machine_rows": int(df["can_fit_one_machine"].sum()),
        "missing_plan_gpu_filled_as_zero": missing_plan_gpu_before_fill,
        "window_seconds": WINDOW
    }])
    save_table(clean_summary, TABLE_DIR / "02_clean_summary.csv")
    print(clean_summary.to_string(index=False))

    save_cols = [
        "job_name", "task_name", "inst_id", "user", "gpu_type",
        "submit_time", "launch_time", "finish_time", "wait_time", "run_time",
        "inst_num", "req_cpu_per_inst", "req_gpu_per_inst", "req_mem_per_inst",
        "req_cpu_total", "req_gpu_total", "req_mem_total",
        "can_fit_one_machine"
    ]
    clean_path = PROCESSED_DIR / "clean_tasks.csv"
    df[save_cols].sort_values("submit_time").to_csv(clean_path, index=False, encoding="utf-8-sig")
    print(f"[保存] {clean_path}")

    # 构造按提交时间统计的负载需求时间序列
    df["window_id"] = (df["submit_time"] // WINDOW).astype(int)
    load = df.groupby("window_id").agg(
        job_count=("job_name", "nunique"),
        task_count=("task_name", "count"),
        cpu_demand=("req_cpu_total", "sum"),
        gpu_demand=("req_gpu_total", "sum"),
        mem_demand=("req_mem_total", "sum"),
        avg_wait_time=("wait_time", "mean"),
        avg_run_time=("run_time", "mean"),
    ).reset_index().sort_values("window_id")

    # 补齐空窗口
    full = pd.DataFrame({"window_id": range(int(load["window_id"].min()), int(load["window_id"].max()) + 1)})
    load = full.merge(load, on="window_id", how="left").fillna(0)
    load["time_seconds"] = load["window_id"] * WINDOW
    load["hour"] = ((load["time_seconds"] // 3600) % 24).astype(int)
    load["day"] = ((load["time_seconds"] // 86400) % 7).astype(int)
    load["hour_sin"] = np.sin(2 * np.pi * load["hour"] / 24)
    load["hour_cos"] = np.cos(2 * np.pi * load["hour"] / 24)

    out_path = PROCESSED_DIR / "load_by_window.csv"
    load.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[保存] {out_path}")

    desc = load[["job_count", "task_count", "cpu_demand", "gpu_demand", "mem_demand",
                 "avg_wait_time", "avg_run_time"]].describe().T.reset_index().rename(columns={"index": "feature"})
    save_table(desc, TABLE_DIR / "02_load_by_window_describe.csv")

    # 需求时间序列图
    plot_n = min(1000, len(load))
    plt.figure(figsize=(10, 5))
    plt.plot(load["window_id"].iloc[:plot_n], load["cpu_demand"].iloc[:plot_n], label="CPU demand")
    plt.plot(load["window_id"].iloc[:plot_n], load["gpu_demand"].iloc[:plot_n], label="GPU demand")
    plt.xlabel("window_id")
    plt.ylabel("resource demand")
    plt.title("CPU/GPU Demand by Time Window")
    plt.legend()
    plt.tight_layout()
    path = FIG_DIR / "04_cpu_gpu_demand_timeseries.png"
    plt.savefig(path, dpi=160)
    print(f"[保存] {path}")
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.plot(load["window_id"].iloc[:plot_n], load["task_count"].iloc[:plot_n])
    plt.xlabel("window_id")
    plt.ylabel("task count")
    plt.title("Task Count by Time Window")
    plt.tight_layout()
    path = FIG_DIR / "05_task_count_timeseries.png"
    plt.savefig(path, dpi=160)
    print(f"[保存] {path}")
    plt.close()

    # 图A：完整时间范围任务到达量 + 1小时滚动平均
    load["elapsed_days"] = (load["time_seconds"] - load["time_seconds"].min()) / 86400
    load["task_count_roll6"] = load["task_count"].rolling(6, min_periods=1).mean()

    plt.figure(figsize=(10, 5))
    plt.plot(load["elapsed_days"], load["task_count"], alpha=0.35, label="Task count")
    plt.plot(load["elapsed_days"], load["task_count_roll6"], label="1-hour rolling mean")
    plt.xlabel("elapsed days")
    plt.ylabel("task count per 10 minutes")
    plt.title("Task Arrivals over Time")
    plt.legend()
    plt.tight_layout()
    path = FIG_DIR / "05_task_count_full_with_rolling.png"
    plt.savefig(path, dpi=160)
    print(f"[保存] {path}")
    plt.close()

    # 图B1：CPU demand 完整时间序列
    load["cpu_demand_roll6"] = load["cpu_demand"].rolling(6, min_periods=1).mean()

    plt.figure(figsize=(10, 5))
    plt.plot(load["elapsed_days"], load["cpu_demand"], alpha=0.35, label="CPU demand")
    plt.plot(load["elapsed_days"], load["cpu_demand_roll6"], label="1-hour rolling mean")
    plt.xlabel("elapsed days")
    plt.ylabel("CPU demand")
    plt.title("CPU Demand over Time")
    plt.legend()
    plt.tight_layout()
    path = FIG_DIR / "06_cpu_demand_full_with_rolling.png"
    plt.savefig(path, dpi=160)
    print(f"[保存] {path}")
    plt.close()

    # 图B2：GPU demand 完整时间序列
    load["gpu_demand_roll6"] = load["gpu_demand"].rolling(6, min_periods=1).mean()

    plt.figure(figsize=(10, 5))
    plt.plot(load["elapsed_days"], load["gpu_demand"], alpha=0.35, label="GPU demand")
    plt.plot(load["elapsed_days"], load["gpu_demand_roll6"], label="1-hour rolling mean")
    plt.xlabel("elapsed days")
    plt.ylabel("GPU demand")
    plt.title("GPU Demand over Time")
    plt.legend()
    plt.tight_layout()
    path = FIG_DIR / "07_gpu_demand_full_with_rolling.png"
    plt.savefig(path, dpi=160)
    print(f"[保存] {path}")
    plt.close()

    # 图C：CPU/GPU 需求压力，即需求 / 集群总容量
    total_cpu = spec["cap_cpu"].sum()
    total_gpu = spec["cap_gpu"].sum()

    load["cpu_pressure"] = load["cpu_demand"] / total_cpu
    load["gpu_pressure"] = load["gpu_demand"] / total_gpu
    load["cpu_pressure_roll6"] = load["cpu_pressure"].rolling(6, min_periods=1).mean()
    load["gpu_pressure_roll6"] = load["gpu_pressure"].rolling(6, min_periods=1).mean()

    plt.figure(figsize=(10, 5))
    plt.plot(load["elapsed_days"], load["cpu_pressure_roll6"], label="CPU pressure")
    plt.plot(load["elapsed_days"], load["gpu_pressure_roll6"], label="GPU pressure")
    plt.xlabel("elapsed days")
    plt.ylabel("demand / cluster capacity")
    plt.title("Normalized CPU/GPU Demand Pressure")
    plt.legend()
    plt.tight_layout()
    path = FIG_DIR / "08_normalized_resource_pressure.png"
    plt.savefig(path, dpi=160)
    print(f"[保存] {path}")
    plt.close()

    load.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[更新保存] {out_path}")

if __name__ == "__main__":
    main()
