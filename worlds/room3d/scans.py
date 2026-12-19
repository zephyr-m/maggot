"""Настоящие предметы 3D-комнаты (ZEP-98, питч world3d Г1а): готовые сканы, а не рисованные фигуры.

Готовое: Google Scanned Objects (сканы настоящих вещей с текстурами, CC BY 4.0), уже переведённые
в MJCF для MuJoCo (github.com/kevinzakka/mujoco_scanned_objects, MIT, obj2mjcf; столкновения —
32 выпуклые части V-HACD). Решение Zephyr 19.12: «яблоко должно быть похоже на яблоко». Скан
выбран глазами (лист сканов в треде), кто не похож — ждёт Objaverse (питч Г1а), до тех пор
понятие в комнате — шар своего материала (room.py).

В git — только список и хеши: сами сканы скачиваются одной командой в .cache/scans
(`python -m worlds.room3d.scans fetch`), коммит закреплён, model.obj сверяется по sha256.
Масштаб — настоящий (метры скана). Масса — плотность материала понятия × объём столкновений.
"""

import fcntl
import hashlib
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/kevinzakka/mujoco_scanned_objects"
COMMIT = "6ff8d275cebfd5b47e49685e3cfbe64b20e49a3c"
CACHE = Path(__file__).resolve().parents[2] / ".cache" / "scans"
SCANS = {  # понятие: (папка скана, sha256 model.obj)
    "машина": ("FIRE_TRUCK", "c9b96e96071521a8"),
    "мишка": ("Lovable_Huggable_Cuddly_Boutique_Teddy_Bear_Beige", "71ac29bcdc8df2a0"),
    "кукла": ("GRANDFATHER_DOLL", "26bea040710f28fa"),
    "собака": ("Dog", "5f6a711ad6d512c2"),
    "чашка": ("Cole_Hardware_Mug_Classic_Blue", "cc225c31be36ea28"),
    "книжка": (
        "Eat_to_Live_The_Amazing_NutrientRich_Program_for_Fast_and_Sustained_Weight_Loss_Revised_Edition_Book",
        "2e79ba3aec394e45",
    ),
    "шапка": ("DPC_Handmade_Hat_Brown", "385e26dcfd004b86"),
    "ботинок": ("MARTIN_WEDGE_LACE_BOOT", "6294939196b5b9f8"),
    "часы": ("Crosley_Alarm_Clock_Vintage_Metal", "e3b2e4db396aeeac"),
    "лампа": ("3D_Dollhouse_Lamp", "b58b3d230ae0df62"),
}


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def model(name, cache=CACHE):
    """Путь к MJCF скана понятия; FileNotFoundError, если скан не скачан или испорчен."""
    folder, digest = SCANS[name]
    path = cache / "models" / folder / "model.xml"
    obj = path.with_name("model.obj")
    if not obj.exists():
        raise FileNotFoundError(f"скан «{name}» не скачан: python -m worlds.room3d.scans fetch")
    if _digest(obj) != digest:
        raise FileNotFoundError(f"скан «{name}» не совпадает с хешем: удалите {cache} и скачайте заново")
    return path


def checkout(cache, repo, commit, paths, ready):
    """Готовое по git: только папки paths репозитория repo на коммите commit в cache.

    ready() сверяет скачанное (FileNotFoundError — нет или испорчено). Уже сверенное не качается;
    параллельные вызовы (pytest -n) ждут друг друга.
    """
    cache.mkdir(parents=True, exist_ok=True)
    with cache.with_suffix(".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            return ready()
        except FileNotFoundError:
            pass
        git = ["git", "-C", str(cache)]
        if not (cache / ".git").exists():
            subprocess.run([*git, "init", "-q"], check=True)
            subprocess.run([*git, "remote", "add", "origin", repo], check=True)
        subprocess.run([*git, "sparse-checkout", "set", *paths], check=True)
        subprocess.run(
            [*git, "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", commit], check=True
        )
        subprocess.run([*git, "checkout", "-q", commit], check=True)
        return ready()


def fetch(cache=CACHE):
    """Скачать сканы всех понятий SCANS (только их папки) на закреплённом коммите."""
    paths = [f"models/{f}" for f, _ in SCANS.values()]
    return checkout(cache, REPO, COMMIT, paths, lambda: [model(n, cache) for n in SCANS])


if __name__ == "__main__":
    if sys.argv[1:] != ["fetch"]:
        sys.exit("python -m worlds.room3d.scans fetch")
    for p in fetch():
        print(p.parent.name)
