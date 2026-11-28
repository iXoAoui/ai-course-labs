from pathlib import Path

# 数据集 data 文件夹路径
DATA_DIR = Path(r"D:\Desktop\cluster-trace-gpu-v2020\data")

# 项目根目录：AI02
PROJECT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
FIG_DIR = PROJECT_DIR / "reports" / "figures"
TABLE_DIR = PROJECT_DIR / "reports" / "tables"

for p in [PROCESSED_DIR, FIG_DIR, TABLE_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# 聚合时间窗口。初学者建议 60 分钟；数据量较小时可改 30 或 10。
BIN_MINUTES = 60

# 为避免电脑内存不足，可以先读取前 N 行调试。
# 正式实验可改为 None 读取全部，或改成 3000000/5000000。
MAX_ROWS_MACHINE_METRIC = None

RANDOM_STATE = 42
