from __future__ import annotations

import shutil
import subprocess
import sys

from common import OFFICIAL_EVAL_DIR, SYSTEMS_DIR, WEPS_ROOT, ensure_dirs, truth_dir_for_split


def main() -> None:
    ensure_dirs()
    java = shutil.which("java")
    if not java:
        raise RuntimeError("未找到 java。请安装 JDK/JRE，并确认在终端执行 java -version 成功。")

    scorer_dir = WEPS_ROOT / "scorer"
    jar = scorer_dir / "wepsEvaluation.jar"
    keys_dir = truth_dir_for_split("test")
    if not jar.is_file():
        raise FileNotFoundError(f"缺少官方 scorer：{jar}")
    if not keys_dir.is_dir():
        raise FileNotFoundError(f"缺少官方测试金标准：{keys_dir}")
    if not any(path.is_dir() and list(path.glob("*.clust.xml")) for path in SYSTEMS_DIR.iterdir()):
        raise FileNotFoundError("reports/systems 中没有可评价的系统输出。")

    command = [
        java,
        "-cp",
        str(jar),
        "es.nlp.uned.weps.evaluation.SystemScorer",
        str(keys_dir),
        str(SYSTEMS_DIR),
        str(OFFICIAL_EVAL_DIR),
        "-ALLMEASURES",
        "-AllInOne",
        "-OneInOne",
        "-Combined",
        "-overwrite",
        "-average",
    ]
    print("运行命令：")
    print(" ".join(f'"{x}"' if " " in x else x for x in command))

    result = subprocess.run(
        command,
        cwd=scorer_dir,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    log_text = "COMMAND\n" + " ".join(command) + "\n\nSTDOUT\n" + result.stdout + "\nSTDERR\n" + result.stderr
    log_path = OFFICIAL_EVAL_DIR / "official_scorer_console.txt"
    log_path.write_text(log_text, encoding="utf-8")
    print(result.stdout)
    if result.stderr:
        print(result.stderr, file=sys.stderr)
    print(f"控制台日志已保存：{log_path}")
    if result.returncode != 0:
        raise SystemExit(result.returncode)
    print("官方 scorer 运行成功。请保留终端输出和 .eval 文件截图。")


if __name__ == "__main__":
    main()
