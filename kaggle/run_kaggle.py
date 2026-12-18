"""Запуск на Kaggle одной командой (ZEP-3).

    kaggle kernels push -p kaggle/        # с машины, где стоит kaggle CLI и ~/.kaggle/kaggle.json

Ноутбук на Kaggle: клонирует репозиторий на нужной ревизии, ставит зависимости и
гоняет прогон по конфигу. Чекпоинт пишется в /kaggle/working (это вывод ноутбука).
Сессия рвётся ~ через 12 часов: подключите вывод прошлой версии ноутбука как входные
данные (Add data → Notebook output), и прогон продолжится с чекпоинта, а не с нуля.
"""
import glob
import os
import shutil
import subprocess
import sys

REPO = "https://github.com/zephyr-m/maggot.git"
REF = os.environ.get("MAGGOT_REF", "main")
CONFIG = os.environ.get("MAGGOT_CONFIG", "runs/stage1.json")
OUT = "/kaggle/working"

src = "/kaggle/temp/maggot"
if not os.path.isdir(src):
    subprocess.run(["git", "clone", "--depth", "50", "--branch", REF, REPO, src], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", os.path.join(src, "requirements.txt")], check=True)
for ck in glob.glob("/kaggle/input/*/*.ckpt") + glob.glob("/kaggle/input/*/journal.csv"):
    dst = os.path.join(OUT, os.path.basename(ck))
    if not os.path.exists(dst):
        shutil.copy(ck, dst)                       # продолжение с прошлой сессии
        print("resume from", ck)
sys.exit(subprocess.run([sys.executable, "-m", "runs.run", CONFIG, "--out", OUT], cwd=src).returncode)
