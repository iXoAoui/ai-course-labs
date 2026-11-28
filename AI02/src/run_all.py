import subprocess
import sys
from pathlib import Path

scripts = [
    "01_explore_tables.py",
    "02_build_task_load.py",
    "03_train_demand_predict.py",
    "04_scheduler_sim_task.py",
]

here = Path(__file__).resolve().parent
for s in scripts:
    print("\n" + "=" * 80)
    print("运行：", s)
    print("=" * 80)
    r = subprocess.run([sys.executable, str(here / s)])
    if r.returncode != 0:
        raise SystemExit(f"{s} 运行失败。请根据上面的报错处理后再继续。")
