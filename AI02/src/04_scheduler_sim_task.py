import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass, field
from config import DATA_DIR, PROCESSED_DIR, TABLE_DIR, FIG_DIR
from utils import read_trace_csv, safe_numeric, save_table

WINDOW = 600
SIM_MAX_INSTANCES = 8000      # 初次运行建议 3000~8000；电脑不卡后可调大
SIM_MAX_MACHINES = 30        # 初次运行建议 100~300；越大越接近真实集群但越慢
MAX_QUEUE_SCAN = 300          # 每次调度最多扫描等待队列前多少个任务，避免过慢

@dataclass
class SimJob:
    jid: int
    submit: float
    duration: float
    cpu: float
    mem: float
    gpu: float
    start: float = None
    finish: float = None
    machine_idx: int = None

@dataclass
class SimMachine:
    mid: str
    cap_cpu: float
    cap_mem: float
    cap_gpu: float
    used_cpu: float = 0.0
    used_mem: float = 0.0
    used_gpu: float = 0.0

    def can_fit(self, job: SimJob):
        return (
            self.used_cpu + job.cpu <= self.cap_cpu + 1e-9 and
            self.used_mem + job.mem <= self.cap_mem + 1e-9 and
            self.used_gpu + job.gpu <= self.cap_gpu + 1e-9
        )

    def add(self, job: SimJob):
        self.used_cpu += job.cpu
        self.used_mem += job.mem
        self.used_gpu += job.gpu

    def release(self, job: SimJob):
        self.used_cpu -= job.cpu
        self.used_mem -= job.mem
        self.used_gpu -= job.gpu
        self.used_cpu = max(self.used_cpu, 0.0)
        self.used_mem = max(self.used_mem, 0.0)
        self.used_gpu = max(self.used_gpu, 0.0)

def build_instance_jobs():
    df = pd.read_csv(PROCESSED_DIR / "clean_tasks.csv")
    df = df[df["can_fit_one_machine"] == True].copy()

    pred_path = PROCESSED_DIR / "predictions_test_demand.csv"
    if pred_path.exists():
        pred = pd.read_csv(pred_path)
        # 选择测试集中任务数最高的窗口作为中心，取前后 72 个窗口
        # 72 个窗口 × 10 分钟 = 12 小时
        peak_w = int(pred.sort_values("task_count", ascending=False).iloc[0]["window_id"])
        min_w = peak_w - 72
        max_w = peak_w + 72

        df["window_id"] = (df["submit_time"] // WINDOW).astype(int)
        df = df[(df["window_id"] >= min_w) & (df["window_id"] <= max_w)].copy()

        print(f"高负载仿真窗口：{min_w} ~ {max_w}，峰值窗口：{peak_w}")

    df = df.sort_values("submit_time")

    jobs = []
    jid = 0
    for _, r in df.iterrows():
        n = int(max(1, r["inst_num"]))
        for k in range(n):
            jobs.append(SimJob(
                jid=jid,
                submit=float(r["submit_time"]),
                duration=float(r["run_time"]),
                cpu=float(r["req_cpu_per_inst"]),
                mem=float(r["req_mem_per_inst"]),
                gpu=float(r["req_gpu_per_inst"]),
            ))
            jid += 1
            if len(jobs) >= SIM_MAX_INSTANCES:
                return jobs
    return jobs

def build_machines():
    spec = read_trace_csv(DATA_DIR, "pai_machine_spec")
    for c in ["cap_cpu", "cap_mem", "cap_gpu"]:
        spec[c] = safe_numeric(spec[c])
    # 为了更公平，优先选择 GPU 较多的机器参与仿真
    spec = spec.sort_values(["cap_gpu", "cap_cpu", "cap_mem"], ascending=False).head(SIM_MAX_MACHINES)
    return [
        SimMachine(str(r["machine"]), float(r["cap_cpu"]), float(r["cap_mem"]), float(r["cap_gpu"]))
        for _, r in spec.iterrows()
    ]

def load_prediction_map():
    path = PROCESSED_DIR / "predictions_test_demand.csv"
    if not path.exists():
        return {}
    pred = pd.read_csv(path)
    return {
        int(r["window_id"]): {
            "cpu": float(r["pred_cpu_demand"]),
            "gpu": float(r["pred_gpu_demand"]),
            "mem": float(r["pred_mem_demand"]),
            "tasks": float(r["pred_task_count"]),
        }
        for _, r in pred.iterrows()
    }

def first_fit(job, machines, reserve=None):
    for i, m in enumerate(machines):
        if m.can_fit(job):
            return i
    return None

def best_fit(job, machines, reserve=None):
    best_i = None
    best_score = None
    for i, m in enumerate(machines):
        if not m.can_fit(job):
            continue
        rem_cpu = (m.cap_cpu - m.used_cpu - job.cpu) / max(m.cap_cpu, 1e-9)
        rem_mem = (m.cap_mem - m.used_mem - job.mem) / max(m.cap_mem, 1e-9)
        rem_gpu = (m.cap_gpu - m.used_gpu - job.gpu) / max(m.cap_gpu, 1e-9)
        score = rem_cpu + rem_mem + rem_gpu
        if best_score is None or score < best_score:
            best_score = score
            best_i = i
    return best_i

def reserve_ratio_by_prediction(t, pred_map, total_cpu, total_mem, total_gpu):
    wid = int(t // WINDOW)
    p = pred_map.get(wid)
    if p is None:
        return {"cpu": 0.05, "mem": 0.05, "gpu": 0.05}

    cpu_pressure = p["cpu"] / max(total_cpu, 1e-9)
    mem_pressure = p["mem"] / max(total_mem, 1e-9)
    gpu_pressure = p["gpu"] / max(total_gpu, 1e-9)

    # 预测高负载时保留更多资源；预测低负载时减少保留，提升利用率。
    def rule(x):
        # 根据本实验归一化资源压力分布设置阈值：
        # 低负载：保留 3%；中等负载：保留 8%；高负载：保留 15%
        if x >= 0.08:
            return 0.15
        if x >= 0.04:
            return 0.08
        return 0.03

    return {
        "cpu": rule(cpu_pressure),
        "mem": rule(mem_pressure),
        "gpu": rule(gpu_pressure),
    }

def predictive_best_fit(job, machines, reserve):
    # 全局保留：分配后集群剩余资源必须不低于 reserve 比例
    total_cpu = sum(m.cap_cpu for m in machines)
    total_mem = sum(m.cap_mem for m in machines)
    total_gpu = sum(m.cap_gpu for m in machines)
    used_cpu = sum(m.used_cpu for m in machines)
    used_mem = sum(m.used_mem for m in machines)
    used_gpu = sum(m.used_gpu for m in machines)

    if used_cpu + job.cpu > total_cpu * (1 - reserve["cpu"]):
        return None
    if used_mem + job.mem > total_mem * (1 - reserve["mem"]):
        return None
    if used_gpu + job.gpu > total_gpu * (1 - reserve["gpu"]):
        return None

    return best_fit(job, machines)

def simulate(name, jobs, machines, pred_map=None):
    jobs = [SimJob(**vars(j)) for j in jobs]  # 深拷贝 job 状态
    machines = [SimMachine(**vars(m)) for m in machines]
    jobs.sort(key=lambda x: x.submit)

    total_cpu = sum(m.cap_cpu for m in machines)
    total_mem = sum(m.cap_mem for m in machines)
    total_gpu = sum(m.cap_gpu for m in machines)

    waiting = []
    running = []
    completed = []
    i = 0
    t = jobs[0].submit if jobs else 0.0
    last_t = t

    area_cpu = 0.0
    area_mem = 0.0
    area_gpu = 0.0
    util_trace = []

    def update_area(now):
        nonlocal last_t, area_cpu, area_mem, area_gpu
        dt = max(0.0, now - last_t)
        used_cpu = sum(m.used_cpu for m in machines)
        used_mem = sum(m.used_mem for m in machines)
        used_gpu = sum(m.used_gpu for m in machines)
        area_cpu += used_cpu / max(total_cpu, 1e-9) * dt
        area_mem += used_mem / max(total_mem, 1e-9) * dt
        area_gpu += used_gpu / max(total_gpu, 1e-9) * dt
        if dt > 0:
            util_trace.append({
                "time": now,
                "algorithm": name,
                "cpu_util": used_cpu / max(total_cpu, 1e-9),
                "mem_util": used_mem / max(total_mem, 1e-9),
                "gpu_util": used_gpu / max(total_gpu, 1e-9),
                "waiting_jobs": len(waiting),
                "running_jobs": len(running),
            })
        last_t = now

    while len(completed) < len(jobs):
        # 如果无运行任务且无等待任务，直接跳到下一次到达
        if not waiting and not running and i < len(jobs) and t < jobs[i].submit:
            update_area(jobs[i].submit)
            t = jobs[i].submit

        # 加入到达任务
        while i < len(jobs) and jobs[i].submit <= t + 1e-9:
            waiting.append(jobs[i])
            i += 1

        # 释放完成任务
        still_running = []
        for job in running:
            if job.finish <= t + 1e-9:
                machines[job.machine_idx].release(job)
                completed.append(job)
            else:
                still_running.append(job)
        running = still_running

        # 调度等待队列
        changed = True
        while changed and waiting:
            changed = False
            reserve = {"cpu": 0.0, "mem": 0.0, "gpu": 0.0}
            if name == "LP-DS":
                reserve = reserve_ratio_by_prediction(t, pred_map or {}, total_cpu, total_mem, total_gpu)

            scan_n = min(MAX_QUEUE_SCAN, len(waiting))
            for qidx in range(scan_n):
                job = waiting[qidx]
                if name == "FIFO":
                    mi = first_fit(job, machines)
                elif name == "BestFit":
                    mi = best_fit(job, machines)
                elif name == "LP-DS":
                    # 预测调度：优先调度等待时间较长的任务，同时保留预测高峰资源
                    mi = predictive_best_fit(job, machines, reserve)
                else:
                    raise ValueError(name)

                if mi is not None:
                    job.start = t
                    job.finish = t + job.duration
                    job.machine_idx = mi
                    machines[mi].add(job)
                    running.append(job)
                    waiting.pop(qidx)
                    changed = True
                    break

        # 下一个事件：下一任务到达或下一任务完成
        next_times = []
        if i < len(jobs):
            next_times.append(jobs[i].submit)
        if running:
            next_times.append(min(j.finish for j in running))
        if not next_times:
            break
        next_t = min(x for x in next_times if x > t + 1e-9) if any(x > t + 1e-9 for x in next_times) else t + 1.0
        update_area(next_t)
        t = next_t

    if not completed:
        return None, pd.DataFrame()

    waits = np.array([j.start - j.submit for j in completed])
    jcts = np.array([j.finish - j.submit for j in completed])
    total_time = max(j.finish for j in completed) - min(j.submit for j in completed)

    summary = {
        "algorithm": name,
        "completed_jobs": len(completed),
        "total_jobs": len(jobs),
        "avg_wait_time": waits.mean(),
        "p95_wait_time": np.percentile(waits, 95),
        "avg_jct": jcts.mean(),
        "p95_jct": np.percentile(jcts, 95),
        "makespan": total_time,
        "avg_cpu_util": area_cpu / max(total_time, 1e-9),
        "avg_mem_util": area_mem / max(total_time, 1e-9),
        "avg_gpu_util": area_gpu / max(total_time, 1e-9),
    }
    return summary, pd.DataFrame(util_trace)

def main():
    jobs = build_instance_jobs()
    machines = build_machines()
    pred_map = load_prediction_map()
    print(f"仿真实例数：{len(jobs)}，机器数：{len(machines)}")

    if len(jobs) == 0:
        raise ValueError("仿真任务数为 0，请检查 clean_tasks.csv 和 predictions_test_demand.csv 的时间窗口是否匹配。")

    if len(pred_map) == 0:
        raise FileNotFoundError("没有读取到预测结果，请先运行 src/03_train_demand_predict.py")

    rows = []
    traces = []
    for alg in ["FIFO", "BestFit", "LP-DS"]:
        print("运行调度算法：", alg)
        summary, trace = simulate(alg, jobs, machines, pred_map)
        rows.append(summary)
        traces.append(trace)

    result = pd.DataFrame(rows)
    save_table(result, TABLE_DIR / "04_scheduler_comparison_stress.csv")
    print(result.to_string(index=False))

    trace = pd.concat(traces, ignore_index=True)
    trace_path = PROCESSED_DIR / "scheduler_util_trace.csv"
    trace.to_csv(trace_path, index=False, encoding="utf-8-sig")
    print(f"[保存] {trace_path}")

    # 图：平均等待时间
    plt.figure(figsize=(8, 5))
    plt.bar(result["algorithm"], result["avg_wait_time"])
    plt.xlabel("algorithm")
    plt.ylabel("average wait time (s)")
    plt.title("Average Wait Time by Scheduler")
    plt.tight_layout()
    path = FIG_DIR / "07_scheduler_avg_wait_time_stress.png"
    plt.savefig(path, dpi=160)
    print(f"[保存] {path}")
    plt.close()

    # 图：平均 JCT
    plt.figure(figsize=(8, 5))
    plt.bar(result["algorithm"], result["avg_jct"])
    plt.xlabel("algorithm")
    plt.ylabel("average JCT (s)")
    plt.title("Average Job Completion Time by Scheduler")
    plt.tight_layout()
    path = FIG_DIR / "08_scheduler_avg_jct_stress.png"
    plt.savefig(path, dpi=160)
    print(f"[保存] {path}")
    plt.close()

    # 图：GPU 利用率
    plt.figure(figsize=(8, 5))
    plt.bar(result["algorithm"], result["avg_gpu_util"])
    plt.xlabel("algorithm")
    plt.ylabel("average GPU utilization")
    plt.title("Average GPU Utilization by Scheduler")
    plt.tight_layout()
    path = FIG_DIR / "09_scheduler_avg_gpu_util_stress.png"
    plt.savefig(path, dpi=160)
    print(f"[保存] {path}")
    plt.close()

    # 图：利用率时间曲线
    for alg in trace["algorithm"].unique():
        g = trace[trace["algorithm"] == alg].head(500)
        plt.figure(figsize=(10, 5))
        plt.plot(g["time"], g["gpu_util"], label="GPU")
        plt.plot(g["time"], g["cpu_util"], label="CPU")
        plt.xlabel("time")
        plt.ylabel("utilization")
        plt.title(f"Resource Utilization Trace: {alg}")
        plt.legend()
        plt.tight_layout()
        path = FIG_DIR / f"10_util_trace_{alg}.png"
        plt.savefig(path, dpi=160)
        print(f"[保存] {path}")
        plt.close()

if __name__ == "__main__":
    main()
