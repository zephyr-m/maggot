"""Готовые зависимости для прогонов на Kaggle (ZEP-108): ставятся один раз, а не в каждом прогоне.

Свой образ Docker Kaggle не принимает; готовый приём — цепочка ноутбуков (kernel chaining):
вывод одного ноутбука подключается входными данными к другому (kernel_sources). Этот ноутбук
ставит ровно версии из uv.lock в папку (uv export → pip install --target, ZEP-112) и качает модели 3D-комнаты (ToddlerBot,
сканы), упаковывает их в site.tar и cache.tar и пишет ключ. tools/kaggle_run.py зовёт его,
только когда ключ (хеш uv.lock и списков моделей) сменился; прогон run_kaggle.py
распаковывает готовое за секунды вместо ~8 мин установки.
"""

import os
import subprocess
import sys
import tarfile
from pathlib import Path

REPO = "https://github.com/zephyr-m/maggot.git"
REF = "main"  # вписывает tools/kaggle_run.py
KEY = "dev"  # вписывает tools/kaggle_run.py
OUT = Path("/kaggle/working")

src, site = Path("/kaggle/temp/maggot"), Path("/kaggle/temp/site")
if not src.is_dir():
    subprocess.run(["git", "clone", "--depth", "50", "--branch", REF, REPO, str(src)], check=True)
req = Path("/kaggle/temp/locked.txt")  # версии из uv.lock; группа remote — PyOpenGL, проверка видеокарты
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
export = ["uv", "export", "--frozen", "--group", "remote", "--no-emit-project", "-o", str(req)]
subprocess.run([sys.executable, "-m", *export], cwd=src, check=True)
pip = [sys.executable, "-m", "pip", "install", "-q", "--target", str(site)]
subprocess.run([*pip, "-r", str(req)], check=True)
env = os.environ | {"PYTHONPATH": str(site), "PATH": f"{site}/bin:{os.environ['PATH']}"}  # obj2mjcf
for mod in ("worlds.room3d.body", "worlds.room3d.scans", "worlds.room3d.meadow"):
    subprocess.run([sys.executable, "-m", mod, "fetch"], cwd=src, env=env, check=True)
with tarfile.open(OUT / "site.tar", "w") as tar:  # один файл: у вывода Kaggle предел числа файлов
    tar.add(site, arcname="site")
with tarfile.open(OUT / "cache.tar", "w") as tar:
    tar.add(src / ".cache", arcname=".cache")
(OUT / "key.txt").write_text(f"{KEY} {sys.version_info.major}.{sys.version_info.minor}\n")
