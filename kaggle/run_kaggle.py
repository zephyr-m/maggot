"""Запуск на Kaggle одной командой (ZEP-3).

    kaggle kernels push -p kaggle/        # с машины, где стоит kaggle CLI и ~/.kaggle/kaggle.json

Ноутбук на Kaggle: клонирует репозиторий на нужной ревизии, ставит зависимости и
гоняет прогон по конфигу. Чекпоинт пишется в /kaggle/working (это вывод ноутбука).
С GitHub — кнопкой (ZEP-108): Actions → kaggle → Run workflow, или tools/kaggle_run.py: там же
GPU, ожидание и скачивание вывода. Сначала проверка видеокарты (без неё прогон не идёт), потом
зависимости и модели 3D-комнаты (ToddlerBot, сканы).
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
DEPS = os.environ.get("MAGGOT_DEPS", "")  # ключ готовых зависимостей (kaggle/deps_kaggle.py)
OUT = Path("/kaggle/working")

src = Path("/kaggle/temp/maggot")
if not src.is_dir():
    subprocess.run(["git", "clone", "--depth", "50", "--branch", REF, REPO, str(src)], check=True)
PROBE = (  # кто рисует глаза: видеокарта (NVIDIA) или процессор (llvmpipe) — ZEP-108
    "import os; os.environ.setdefault('MUJOCO_GL', 'egl'); os.environ.setdefault('PYOPENGL_PLATFORM', 'egl');"
    "import mujoco; from OpenGL import GL; c = mujoco.GLContext(64, 64); c.make_current();"
    "print(GL.glGetString(GL.GL_RENDERER).decode())"
)


def _sh(*cmd):
    out = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return (out.stdout + out.stderr).strip()


# EGL через драйвер NVIDIA: на Kaggle прописан только Mesa (процессор). Готовый рецепт —
# официальный Colab-туториал MuJoCo: файл вендора glvnd, указывающий на libEGL_nvidia.
NVIDIA_ICD = Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
if not NVIDIA_ICD.exists():
    NVIDIA_ICD.parent.mkdir(parents=True, exist_ok=True)
    NVIDIA_ICD.write_text('{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}\n')
os.environ["MUJOCO_GL"] = os.environ["PYOPENGL_PLATFORM"] = "egl"  # и для прогона ниже
# Готовые зависимости (kaggle/deps_kaggle.py): распаковать за секунды вместо ~8 мин установки.
ready = next(
    (
        k.parent
        for k in Path("/kaggle/input").rglob("key.txt")
        if k.read_text().split() == [DEPS, f"{sys.version_info.major}.{sys.version_info.minor}"]
    ),
    None,
)
if ready:
    for tar in ("site.tar", "cache.tar"):
        dst = Path("/kaggle/temp") if tar == "site.tar" else src
        subprocess.run(["tar", "-xf", str(ready / tar), "-C", str(dst)], check=True)
    site = "/kaggle/temp/site"
    sys.path.insert(0, site)
    os.environ["PYTHONPATH"] = site + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.environ["PATH"] = f"{site}/bin:{os.environ['PATH']}"  # команды пакетов (obj2mjcf)
    print("deps ready:", ready, flush=True)
# Сначала — только MuJoCo и проверка видеокарты: промах стоит минуту, а не полчаса установки.
if not ready:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mujoco>=3.3", "PyOpenGL"], check=True)
probe = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True, check=False)
renderer = probe.stdout.strip() or probe.stderr.strip()[-300:]
gpus = _sh("nvidia-smi", "-L") or "nvidia-smi: нет"
egl = _sh("ls", "/usr/share/glvnd/egl_vendor.d") or "egl_vendor.d: пусто"
egl += " | " + (_sh("sh", "-c", "ldconfig -p | grep -m1 libEGL_nvidia") or "libEGL_nvidia: нет")
(OUT / "renderer.txt").write_text(f"{renderer} | {gpus} | EGL: {egl}\n")
print("renderer:", renderer, "|", gpus, "|", egl, flush=True)
if probe.returncode or "llvmpipe" in renderer.lower():  # без видеокарты не тратим часы
    (OUT / "returncode.txt").write_text("gpu\n")
    sys.exit(0)
if not ready:
    req = Path("/kaggle/temp/locked.txt")  # ровно версии из uv.lock (ZEP-112)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    export = ["uv", "export", "--frozen", "--no-emit-project", "-o", str(req)]
    subprocess.run([sys.executable, "-m", *export], cwd=src, check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(req)], check=True)
for mod in (
    "worlds.room3d.body",
    "worlds.room3d.scans",
    "worlds.room3d.meadow",
):  # модели 3D-комнаты (готовые — не качаются)
    if (src / (mod.replace(".", "/") + ".py")).exists():
        subprocess.run([sys.executable, "-m", mod, "fetch"], cwd=src, check=True)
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
