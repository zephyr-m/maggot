"""Запуск на Kaggle одной командой (ZEP-3).

    kaggle kernels push -p kaggle/        # с машины, где стоит kaggle CLI и ~/.kaggle/kaggle.json

Ноутбук на Kaggle: клонирует репозиторий на нужной ревизии, ставит зависимости и
гоняет прогон по конфигу. Чекпоинт пишется в /kaggle/working (это вывод ноутбука).
С GitHub — кнопкой (ZEP-108): Actions → kaggle → Run workflow, или tools/kaggle_run.py: там же
GPU, ожидание и скачивание вывода. 3D-комнате нужны EGL и модели (ToddlerBot, сканы): ставятся здесь.
Сессия рвётся ~ через 12 часов: подключите вывод прошлой версии ноутбука как входные
данные (Add data → Notebook output), и прогон продолжится с чекпоинта, а не с нуля.
"""

import os
import shutil
import subprocess
import sys
import time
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
subprocess.run(["apt-get", "install", "-y", "-q", "libegl1"], check=False)  # рендер MuJoCo без экрана
for mod in ("worlds.room3d.body", "worlds.room3d.scans"):  # модели 3D-комнаты (если код их знает)
    if (src / (mod.replace(".", "/") + ".py")).exists():
        subprocess.run([sys.executable, "-m", mod, "fetch"], cwd=src, check=True)
PROBE = (  # кто рисует глаза: видеокарта (NVIDIA) или процессор (llvmpipe) — ZEP-108
    "import os; os.environ.setdefault('MUJOCO_GL', 'egl'); os.environ.setdefault('PYOPENGL_PLATFORM', 'egl');"
    "import mujoco; from OpenGL import GL; c = mujoco.GLContext(64, 64); c.make_current();"
    "print(GL.glGetString(GL.GL_RENDERER).decode())"
)
probe = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True, check=False)
renderer = probe.stdout.strip() or probe.stderr.strip()[-300:]
(OUT / "renderer.txt").write_text(renderer + "\n")
print("renderer:", renderer, flush=True)
if probe.returncode or "llvmpipe" in renderer.lower():  # без видеокарты не тратим часы
    (OUT / "returncode.txt").write_text("gpu\n")
    sys.exit(0)
inputs = Path("/kaggle/input")
for ck in [*inputs.glob("*/*.ckpt"), *inputs.glob("*/journal.csv")]:
    dst = OUT / ck.name
    if not dst.exists():
        shutil.copy(ck, dst)  # продолжение с прошлой сессии
        print("resume from", ck)
start = time.time()
run = subprocess.run([sys.executable, "-m", "runs.run", CONFIG, "--out", str(OUT)], cwd=src, check=False)
for f in (src / "results").glob("*"):  # сводки results/ — в вывод ноутбука
    if f.stat().st_mtime > start:
        shutil.copy(f, OUT / f.name)
(OUT / "returncode.txt").write_text(f"{run.returncode}\n")  # 0 — вехи пройдены, 1 — нет или сбой
