"""Поляна вместо комнаты (ZEP-104, пожелание Zephyr 19.12): небо с облаками, солнце, трава, дерево.

Готовое: ассеты Poly Haven (CC0) — небо kloofendal_48d_partly_cloudy_puresky (полдень, облака),
трава leafy_grass, дерево searsia_lucida (листья — геометрия: MuJoCo не умеет прозрачность по
текстуре, у деревьев с листьями-картинками вместо листьев были бы квадраты). Вода — пруд water.py.

Небо — скайбокс MuJoCo: панорама → куб (py360convert, раскладка «крест» 3×4). Солнце — направленный
свет из той же точки неба, где солнце на панораме. Трава — текстура на полу и на лугу вокруг до
горизонта (стены убраны, луг ловит укатившееся). Дерево — один куст-деревце набора (вариант «a»,
2,3 м, настоящий размер), видимая сетка без столкновений, ствол — капсула.

В git — только адреса и sha256; сами файлы скачиваются в .cache/meadow
(`python -m worlds.room3d.meadow fetch`), сверяются по хешу, небо и дерево готовятся один раз.
"""

import fcntl
import hashlib
import sys
import urllib.request

import numpy as np

from worlds.room3d import scans

CACHE = scans.CACHE.parent / "meadow"
URL = "https://dl.polyhaven.org/file/ph-assets"
FILES = {  # файл в кэше: (адрес на Poly Haven, sha256)
    "sky.jpg": (
        "HDRIs/extra/Tonemapped%20JPG/kloofendal_48d_partly_cloudy_puresky.jpg",
        "2bdd7abe32f1d2f7",
    ),
    "grass.jpg": ("Textures/jpg/1k/leafy_grass/leafy_grass_diff_1k.jpg", "cfa40bc9d9417d18"),
    "tree.gltf": ("Models/gltf/1k/searsia_lucida/searsia_lucida_1k.gltf", "ebdc8d776c058b9a"),
    "searsia_lucida.bin": ("Models/gltf/8k/searsia_lucida/searsia_lucida.bin", "e0be13cac215725d"),
    "textures/searsia_lucida_diff_1k.jpg": (
        "Models/jpg/1k/searsia_lucida/searsia_lucida_diff_1k.jpg",
        "5d99ed106c6629d9",
    ),
}
SKY = 512  # сторона грани куба неба, пикс.
SUN = (0.339, -0.467, 0.817)  # направление на солнце панорамы (x, y, z), расчёт — _sun()
TREE = (-0.9, 2.1)  # дерево на поляне, м: левее взгляда, за предметами
TRUNK = (0.06, 0.7)  # ствол: радиус и половина высоты капсулы, м
FAR = 30.0  # луг до горизонта, м
GRASS = 1.0  # сторона плитки травы, м
GREEN = "0.55 0.9 0.4 1"  # тон травы: сканы Poly Haven — сухая земля, глазу 64×64 — бурое пятно (Zephyr: «пустыня»)


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def ready(cache=CACHE):
    """Пути к готовым небу, траве и дереву; FileNotFoundError, если не скачано или испорчено."""
    for name, (_, digest) in FILES.items():
        path = cache / name
        if not path.exists() or _digest(path) != digest:
            raise FileNotFoundError(f"поляна не скачана: python -m worlds.room3d.meadow fetch ({name})")
    out = {k: cache / f for k, f in (("небо", "sky.png"), ("трава", "grass.png"), ("дерево", "tree.obj"))}
    if not all(p.exists() for p in out.values()):
        raise FileNotFoundError("поляна не подготовлена: python -m worlds.room3d.meadow fetch")
    return out


def fetch(cache=CACHE):
    """Скачать ассеты FILES, сверить хеши, приготовить куб неба и сетку дерева (один раз)."""
    cache.mkdir(parents=True, exist_ok=True)
    with cache.with_suffix(".lock").open("w") as lock:  # параллельные вызовы (pytest -n) ждут друг друга
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            return ready(cache)
        except FileNotFoundError:
            pass
        for name, (url, digest) in FILES.items():
            path = cache / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists() or _digest(path) != digest:
                urllib.request.urlretrieve(f"{URL}/{url}", path)
        _sky(cache)
        _tree(cache)
        return ready(cache)


def _panorama(cache):
    from PIL import Image  # noqa: PLC0415 — только при fetch

    Image.MAX_IMAGE_PIXELS = None  # панорама 8192×4096
    return np.asarray(Image.open(cache / "sky.jpg").convert("RGB").resize((4 * SKY, 2 * SKY)))


def _sky(cache):
    """Панорама → крест куба 3×4 для скайбокса MuJoCo (py360convert); трава → PNG."""
    import py360convert  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    dice = py360convert.e2c(_panorama(cache), face_w=SKY, cube_format="dice")
    Image.fromarray(dice.astype(np.uint8)).save(cache / "sky.png")
    Image.open(cache / "grass.jpg").save(cache / "grass.png")  # MuJoCo читает текстуры только PNG


def _sun(cache=CACHE):
    """Направление на самую яркую точку панорамы (солнце) в осях комнаты; так получен SUN."""
    gray = _panorama(cache).mean(-1)
    row, col = np.unravel_index(gray.argmax(), gray.shape)
    up = np.pi / 2 - np.pi * (row + 0.5) / gray.shape[0]
    lon = 2 * np.pi * (col + 0.5) / gray.shape[1] - np.pi
    return np.cos(up) * np.sin(lon), -np.cos(up) * np.cos(lon), np.sin(up)  # оси куба py360convert в MuJoCo


def _tree(cache):
    """Вариант «a» набора: Z вверх, комель в начале координат, .obj с текстурой для MuJoCo."""
    import trimesh  # noqa: PLC0415

    scene = trimesh.load(cache / "tree.gltf", force="scene")
    parts = []
    for node in scene.graph.nodes_geometry:
        if node.startswith("searsia_lucida_a_"):
            transform, geometry = scene.graph[node]
            parts.append(scene.geometry[geometry].copy().apply_transform(transform))
    mesh = trimesh.util.concatenate(parts)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))  # glTF Y вверх
    lo = mesh.bounds[0]
    base = mesh.vertices[mesh.vertices[:, 2] < lo[2] + 0.05].mean(0)  # комель — низ ствола
    mesh.apply_translation([-base[0], -base[1], -lo[2]])
    mat = mesh.visual.material
    mesh.visual.material = mat.to_simple() if hasattr(mat, "to_simple") else mat
    mesh.export(cache / "tree.obj")


def xml(paths):
    """Ассеты и тела поляны для MJCF: (asset, worldbody, свет солнца)."""
    asset = (
        f'<texture name="небо" type="skybox" file="{paths["небо"]}" gridsize="3 4" '
        'gridlayout=".U..LFRB.D.."/>'
        f'<texture name="трава" type="2d" file="{paths["трава"]}"/>'
        f'<material name="трава" texture="трава" texrepeat="{1 / GRASS} {1 / GRASS}" texuniform="true" '
        f'rgba="{GREEN}" specular="0" shininess="0"/>'
        f'<mesh name="дерево" file="{paths["дерево"]}"/>'
    )
    tree = paths["дерево"].with_name("material_0.png")
    if tree.exists():
        asset += f'<texture name="дерево" type="2d" file="{tree}"/><material name="дерево" texture="дерево"/>'
    look = ' material="дерево"' if tree.exists() else ' rgba="0.3 0.4 0.2 1"'
    r, h = TRUNK
    x, y = TREE
    body = (
        f'<body name="дерево" pos="{x} {y} 0">'
        f'<geom name="крона" type="mesh" mesh="дерево"{look} contype="0" conaffinity="0" group="1"/>'
        f'<geom name="дерево" type="capsule" size="{r} {h}" pos="0 0 {h}" rgba="0 0 0 0" group="3"/>'
        "</body>"
    )
    sun = " ".join(f"{v:.3f}" for v in -np.array(SUN))
    light = (
        f'<light name="солнце" directional="true" dir="{sun}" diffuse="1 0.96 0.88" specular="0.2 0.2 0.2"/>'
    )
    return asset, body, light


def meadow_ground(half):
    """Луг вокруг поля ±half до горизонта: четыре плиты травы вровень с полом (вместо стен)."""
    w = FAR / 2
    slabs = [
        (0, half + w, half + FAR, w),
        (0, -half - w, half + FAR, w),
        (half + w, 0, w, half),
        (-half - w, 0, w, half),
    ]
    return "".join(
        f'<geom name="луг{k}" type="box" pos="{x} {y} -0.1" size="{sx} {sy} 0.1" material="трава"/>'
        for k, (x, y, sx, sy) in enumerate(slabs)
    )


if __name__ == "__main__":
    if sys.argv[1:] != ["fetch"]:
        sys.exit("python -m worlds.room3d.meadow fetch")
    for p in fetch().values():
        print(p)
