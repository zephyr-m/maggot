"""Запуск на Kaggle одной командой (ZEP-3).

    kaggle kernels push -p kaggle/        # с машины, где стоит kaggle CLI и ~/.kaggle/kaggle.json

Ноутбук на Kaggle: клонирует репозиторий на нужной ревизии, ставит зависимости и
гоняет прогон по конфигу. Чекпоинт пишется в /kaggle/working (это вывод ноутбука).
Сессия рвётся ~ через 12 часов: подключите вывод прошлой версии ноутбука как входные
данные (Add data → Notebook output), и прогон продолжится с чекпоинта, а не с нуля.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/zephyr-m/maggot.git"
REF = os.environ.get("MAGGOT_REF", "main")
CONFIG = os.environ.get("MAGGOT_CONFIG", "runs/stage1.json")
OUT = Path("/kaggle/working")

src = Path("/kaggle/temp/maggot")
if not src.is_dir():
    subprocess.run(["git", "clone", "--depth", "50", "--branch", REF, REPO, str(src)], check=True)
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-r", str(src / "requirements.txt")], check=True
)
inputs = Path("/kaggle/input")
for ck in [*inputs.glob("*/*.ckpt"), *inputs.glob("*/journal.csv")]:
    dst = OUT / ck.name
    if not dst.exists():
        shutil.copy(ck, dst)  # продолжение с прошлой сессии
        print("resume from", ck)
run = subprocess.run([sys.executable, "-m", "runs.run", CONFIG, "--out", str(OUT)], cwd=src, check=False)
sys.exit(run.returncode)  # код возврата прогона = вердикт, не исключение
