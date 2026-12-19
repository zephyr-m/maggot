"""Настоящие предметы 3D-комнаты (ZEP-98, питч world3d Г1а): готовые сканы, а не рисованные фигуры.

Готовое: Google Scanned Objects (сканы настоящих вещей с текстурами, CC BY 4.0), уже переведённые
в MJCF для MuJoCo (github.com/kevinzakka/mujoco_scanned_objects, MIT, obj2mjcf; столкновения —
32 выпуклые части V-HACD). Решение Zephyr 19.12: «яблоко должно быть похоже на яблоко». Скан
выбран глазами (лист сканов в треде), кто не похож — ждёт Objaverse (питч Г1а), до тех пор
понятие в комнате — шар своего материала (room.py).

В git — только список и хеши: сами сканы скачиваются одной командой в .cache/scans
(`python -m worlds.room3d.scans fetch`), коммит закреплён, model.obj сверяется по sha256.
Масштаб — настоящий (метры скана). Масса — плотность материала понятия × объём столкновений.

Остальные 12 понятий (ZEP-103) — модели Objaverse (Deitke et al. 2023, Hugging Face, только CC BY),
выбранные Zephyr 19.12 по листу превью (по 3 на понятие). Ревизия набора и sha256 .glb закреплены.
Перевод в MJCF при fetch — тот же путь, что у сканов: obj2mjcf (столкновения — до 32 выпуклых частей
CoACD, преемник V-HACD, сид 0); масштаб — длинная сторона понятия в метрах (у моделей нет своего).
"""

import fcntl
import hashlib
import shutil
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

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
OBJAVERSE_URL = (
    "https://huggingface.co/datasets/allenai/objaverse/resolve/d77892b9b88fbd7967754d6f022fe8fe2bec15a9"
)
OBJAVERSE = {  # понятие: (путь .glb в наборе, sha256 .glb, длинная сторона м, автор CC BY на Sketchfab)
    "мяч": ("000-107/deb540e37ceb45a0a22c7b2169a3c69e", "2f73d8b3bc0c4b3f", 0.20, "SpeedVenom"),
    "кубик": ("000-082/19119b8686a9495f95f85ec370df31de", "a274c662adc68997", 0.06, "AlexanderRuz"),
    "кот": ("000-022/6fd942297dc34b6cb12dca4be2710b80", "3ff3bd7878421a73", 0.40, "yiuvince"),
    "птичка": ("000-000/009059d29da14895b557112bcd43f39c", "be82dcec5692a540", 0.15, "isamedta"),
    "рыбка": ("000-159/6ebecb69f35d461bac7d2ced50380c2d", "bea2a6b7ac723e24", 0.15, "irvinlin"),
    "утка": ("000-129/a84cecb600c04eeba60d02f99b8b154b", "a83f16e5422d8182", 0.10, "emilsvfx"),
    "ложка": ("000-068/8ed15f3bd59f4805b3720e07c4155a7b", "fcde4b60cb005161", 0.15, "AmiraGerasimova"),
    "бутылочка": ("000-087/1bc2987dfc054796b5ab09f1bff1e569", "a7fd30189c273229", 0.16, "subrosian"),
    "яблоко": ("000-135/0b9a44cb896d4076913e85b3782b81b1", "1f8278e3b267de89", 0.08, "edemaistre"),
    "банан": ("000-092/e0c2951ac0ca47b8978b2a6eca426c3f", "9b182af22fbc41b7", 0.19, "ShekhirevaVictoria"),
    "хлеб": ("000-087/daf4801f72ae4f9eba9c338afbbb2926", "6c3a64edbf3cc064", 0.25, "Igrodev"),
    "цветок": ("000-152/89027bd07cfb4856a7f8b7db8c955f25", "4292a3a063179b4b", 0.40, "keithito"),
}
REAL = {**SCANS, **OBJAVERSE}  # все понятия с настоящей формой
TEXTURE = 512  # сторона текстуры модели, пикс.: глазу 64×64 больше не нужно


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def model(name, cache=CACHE):
    """Путь к MJCF скана понятия; FileNotFoundError, если скан не скачан или испорчен."""
    if name in OBJAVERSE:
        return _objaverse(name, cache)
    folder, digest = SCANS[name]
    path = cache / "models" / folder / "model.xml"
    obj = path.with_name("model.obj")
    if not obj.exists():
        raise FileNotFoundError(f"скан «{name}» не скачан: python -m worlds.room3d.scans fetch")
    if _digest(obj) != digest:
        raise FileNotFoundError(f"скан «{name}» не совпадает с хешем: удалите {cache} и скачайте заново")
    return path


def _objaverse(name, cache):
    glb, digest, _, _ = OBJAVERSE[name]
    src = cache / "objaverse" / f"{glb.split('/')[1]}.glb"
    path = src.with_suffix("") / "model" / "model.xml"
    if not src.exists() or not path.exists():
        raise FileNotFoundError(f"модель «{name}» не скачана: python -m worlds.room3d.scans fetch")
    if _digest(src) != digest:
        raise FileNotFoundError(f"модель «{name}» не совпадает с хешем: удалите {cache} и скачайте заново")
    return path


def _convert(name, cache):
    """Скачать .glb понятия и перевести в MJCF: Z вверх, длинная сторона по OBJAVERSE, дно на z=0."""
    import trimesh  # noqa: PLC0415

    glb, digest, size, _ = OBJAVERSE[name]
    src = cache / "objaverse" / f"{glb.split('/')[1]}.glb"
    src.parent.mkdir(parents=True, exist_ok=True)
    if not src.exists() or _digest(src) != digest:
        urllib.request.urlretrieve(f"{OBJAVERSE_URL}/glbs/{glb}.glb", src)
    out = src.with_suffix("")
    mesh = trimesh.load(src, force="scene").to_mesh()
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))  # glTF Y вверх
    mesh.apply_scale(size / mesh.extents.max())
    lo, hi = mesh.bounds
    mesh.apply_translation([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
    mat = mesh.visual.material
    mat = mat.to_simple() if hasattr(mat, "to_simple") else mat
    if getattr(mat, "image", None) is not None:
        mat.image = mat.image.convert("RGB")
        mat.image.thumbnail((TEXTURE, TEXTURE))
    mesh.visual.material = mat
    out.mkdir(exist_ok=True)
    mesh.export(out / "model.obj")
    subprocess.run(
        [
            *("obj2mjcf", "--obj-dir", str(out), "--save-mjcf", "--overwrite", "--decompose"),
            *("--coacd-args.max-convex-hull", "32", "--coacd-args.seed", "0"),
        ],
        check=True,
        capture_output=True,
    )
    for png in out.glob("*.png"):  # obj2mjcf переносит не все текстуры .mtl рядом с model.xml
        if not (out / "model" / png.name).exists():
            shutil.copy(png, out / "model" / png.name)
    _rest(out / "model" / "model.xml")


def _rest(path, seconds=5.0):
    """Поза покоя: модель падает на пол в MuJoCo и ложится, как ляжет сама; поза пишется в model.xml.

    Иначе высокий предмет (цветы в банке) валится уже в комнате — со звуком, а мяч из выпуклых
    кусков качается. Плотность одна на все куски, как в комнате (room._attach), — тот же центр масс.
    """
    import mujoco  # noqa: PLC0415 — только при fetch

    spec = mujoco.MjSpec.from_file(str(path))
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.1])
    body = spec.body("model")
    body.add_freejoint()
    for g in body.geoms:
        g.density = 0 if g.contype == 0 else 1000.0
    model = spec.compile()
    data = mujoco.MjData(model)
    while data.time < seconds:
        mujoco.mj_step(model, data)
    x, y = data.qpos[:2] - data.subtree_com[1, :2]  # центр масс над началом: комната ставит по центру
    z, quat = data.qpos[2], data.qpos[3:7] / np.linalg.norm(data.qpos[3:7])
    text = path.read_text().replace(
        '<body name="model">',
        f'<body name="model" pos="{x:.5f} {y:.5f} {z:.5f}" quat="{" ".join(f"{q:.6f}" for q in quat)}">',
        1,
    )
    path.write_text(text)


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
    """Скачать все понятия REAL: сканы SCANS (только их папки) на закреплённом коммите и OBJAVERSE."""
    obj = cache / "objaverse"
    obj.mkdir(parents=True, exist_ok=True)
    with obj.with_suffix(".lock").open("w") as lock:  # параллельные вызовы (pytest -n) ждут друг друга
        fcntl.flock(lock, fcntl.LOCK_EX)
        todo = [n for n in OBJAVERSE if not _ok(n, cache)]
        with ThreadPoolExecutor() as pool:  # CoACD ~20 с на модель: параллельно
            list(pool.map(lambda n: _convert(n, cache), todo))
    paths = [f"models/{f}" for f, _ in SCANS.values()]
    checkout(cache, REPO, COMMIT, paths, lambda: [model(n, cache) for n in SCANS])
    return [model(n, cache) for n in REAL]


def _ok(name, cache):
    try:
        return model(name, cache).exists()
    except FileNotFoundError:
        return False


if __name__ == "__main__":
    if sys.argv[1:] != ["fetch"]:
        sys.exit("python -m worlds.room3d.scans fetch")
    for p in fetch():
        print(p.parent.name)
