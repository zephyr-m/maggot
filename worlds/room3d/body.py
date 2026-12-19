"""Тело Maggot в 3D-комнате (ZEP-99, питч world3d Г2): ToddlerBot, сидит, голова и руки живые.

Готовое: ToddlerBot (Stanford, github.com/hshi74/toddlerbot; код MIT, модель и чертежи
CC BY-NC-SA 4.0) — открытый гуманоид 56 см, 30 суставов, MJCF для MuJoCo. Решение Zephyr 19.12:
тело ToddlerBot, чтобы мозг потом переехал в настоящего робота почти без переделок. Модель
скачивается одной командой на закреплённом коммите (как сканы), в git не лежит.

Что меняем в готовой модели (и только это):
- кисти: родных пальцев нет — своя кисть с 4 пальцами (hand.py, решение Zephyr 19.12);
- приводы: моторы по моменту → позиционные, как сервоприводы Dynamixel настоящего робота;
- столкновения: тело касается мира (пол, предметы), но не себя (свои пары модели остаются);
- глаза: две камеры на голове (≈4 см), сводятся на точку взгляда (room.py);
- поза: сидит на полу, ноги вперёд — в этом этапе не ходит (питч, No-gos); ноги и пояс держат позу;
- видимые части проще: в чертежах ≈1,4 млн треугольников, а пиксель глаза 64×64 на 0,3 м ≈ 5 мм;
  вершины сводятся в клетки CELL (vertex clustering, Rossignac & Borrel 1993, через trimesh).
  Масса и инерция заданы в модели явно, столкновения — свои сетки: физика та же.
"""

import hashlib
import os

import mujoco
import numpy as np
import trimesh

from worlds.room3d import hand, scans

REPO = "https://github.com/hshi74/toddlerbot"
COMMIT = "6258f95d23d86c02f01e6d3e6763a9986c2cf8ec"
FOLDER = "toddlerbot/descriptions/toddlerbot_2xc"
MODEL = "toddlerbot_2xc_fixed.xml"
DIGEST = "fc815e22e8cf5ac6"  # sha256 MJCF модели
CACHE = scans.CACHE.parent / "toddlerbot"
KP = 4.0  # жёсткость позиционных приводов, Н·м/рад (сервопривод держит заданный угол)
FORCE = 2.0  # предел момента привода, Н·м (Dynamixel XC/XM ≈ 1–4)
SIT = {  # сидит: ноги вперёд, руки перед собой
    "left_hip_pitch": -1.57,
    "right_hip_pitch": 1.57,
    "left_shoulder_pitch": -0.8,
    "right_shoulder_pitch": 0.8,
}
FREE = (
    "neck",
    "shoulder",
    "elbow",
    "wrist",
    "сжать",
    "палец",
    "большой",
)  # приводы мозга; ноги и пояс держат позу
REST = (8, 30)  # кадров покоя между вспышками лепета (de Vries, Prechtl)
BURST = (6, 20)  # кадров вспышки: привод идёт к новой цели
REACH = 0.35  # доля диапазона сустава, на которую уходит вспышка от позы покоя
EYE = (0.026, 0.02, 0.05)  # глаз в системе головы: вперёд, вбок (полрасстояния), вверх, м
FACE = 0.5 * np.pi  # робот смотрит вдоль +x, комната — вдоль +y
CELL = 0.003  # клетка упрощения видимых частей, м (меньше пикселя глаза)


def model(cache=CACHE):
    """Путь к MJCF ToddlerBot; FileNotFoundError, если не скачан или испорчен."""
    path = cache / FOLDER / MODEL
    if not path.exists():
        raise FileNotFoundError("ToddlerBot не скачан: python -m worlds.room3d.body fetch")
    if hashlib.sha256(path.read_bytes()).hexdigest()[:16] != DIGEST:
        raise FileNotFoundError(f"ToddlerBot не совпадает с хешем: удалите {cache} и скачайте заново")
    return path


def fetch(cache=CACHE):
    """Скачать модель ToddlerBot (только её папку) на закреплённом коммите."""
    return scans.checkout(cache, REPO, COMMIT, [FOLDER], lambda: model(cache))


def _lite(robot, cache):
    """Видимые части тела — упрощённые копии сеток в cache/lite (считаются один раз)."""
    out = cache / "lite"
    out.mkdir(parents=True, exist_ok=True)
    src = model(cache).parent / robot.meshdir
    for mesh in robot.meshes:
        lite = out / mesh.file
        if not mesh.file.endswith("_visual.stl"):
            continue
        if not lite.exists():
            m = trimesh.load(src / mesh.file)
            m = trimesh.Trimesh(np.round(m.vertices / CELL) * CELL, m.faces)
            m.update_faces(m.nondegenerate_faces())
            m.update_faces(m.unique_faces())
            m.remove_unreferenced_vertices()
            tmp = lite.with_suffix(f".{os.getpid()}.stl")
            m.export(tmp)
            tmp.replace(lite)  # сиды параллельно: копия появляется целиком
        mesh.file = str(lite.resolve())


def _hand(robot, side):
    """Снять родную кисть (ладонь-лопатку) и поставить свою с 4 пальцами."""
    wrist = robot.body(f"{side}_hand")
    gone = {g.name for g in wrist.geoms}
    for p in [p for p in robot.pairs if p.geomname1 in gone or p.geomname2 in gone]:
        robot.delete(p)
    for g in list(wrist.geoms):
        robot.delete(g)
    for s in list(wrist.sites):
        robot.delete(s)
    wrist.add_frame(pos=[0.0175 if side == "left" else -0.0205, 0.0045, -0.03]).attach_body(
        hand.spec(side).body("кисть"), f"{side}_", ""
    )


def build(spec, cache=CACHE):
    """Посадить ToddlerBot в комнату spec (у начала координат, лицом к +y). Возвращает префикс имён."""
    robot = mujoco.MjSpec.from_file(str(model(cache)))
    _lite(robot, cache)
    for side in ("left", "right"):
        _hand(robot, side)
    for g in robot.geoms:
        if g.contype or g.group == 3:  # столкновения: мир — да, себя — только свои пары модели
            g.contype, g.conaffinity = 2, 1
    for a in robot.actuators:
        a.set_to_position(kp=KP, kv=0.1 * KP)
        a.forcerange = [-FORCE, FORCE]
        a.forcelimited = True
        a.ctrlrange = robot.joint(a.target).range
    for side in ("left", "right"):
        hand.grip(robot, f"{side}_")
    head = robot.body("head")
    for name, y in (("левый", EYE[1]), ("правый", -EYE[1])):
        head.add_camera(name=name, pos=[EYE[0], y, EYE[2]], mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY)
    frame = spec.worldbody.add_frame(quat=[np.cos(FACE / 2), 0, 0, np.sin(FACE / 2)], pos=[0, 0, 0.17])
    spec.attach(robot, prefix="тело_", frame=frame)
    for name in ("левый", "правый"):
        cam = spec.camera(f"тело_{name}")
        cam.targetbody = "взгляд"
        cam.fovy = 60
    return "тело_"


def sit(model, data, prefix):
    """Поза «сидит»: ноги вперёд, всё остальное — как в модели; приводы держат эту позу."""
    for joint, angle in SIT.items():
        data.qpos[model.joint(f"{prefix}{joint}").qposadr[0]] = angle
    for a in range(model.nu):
        if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT:
            data.ctrl[a] = data.qpos[model.jnt_qposadr[model.actuator_trnid[a, 0]]]
    mujoco.mj_forward(model, data)


def motors(model, prefix):
    """Приводы, отданные мозгу: шея, руки, кисти (синергия и пальцы по отдельности)."""
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in range(model.nu)]
    return [a for a, n in enumerate(names) if n.startswith(prefix) and any(k in n for k in FREE)]


def babble(rng, model, data, prefix, n):
    """Моторный лепет рук и головы на n кадров: паузы и вспышки к случайной цели (de Vries 1982).

    Цели — позиции приводов (n, len(motors)); пальцы по отдельности молчат (0): им учится сам.
    """
    ids = motors(model, prefix)
    rest = data.ctrl[ids].copy()
    lo, hi = model.actuator_ctrlrange[ids].T
    alone = np.array(
        [
            model.actuator_gaintype[a] == mujoco.mjtGain.mjGAIN_FIXED
            and model.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_NONE
            for a in ids
        ]
    )
    out, now, t = np.empty((n, len(ids))), rest.copy(), 0
    while t < n:
        k = min(n - t, rng.integers(*REST))
        out[t : t + k] = now
        t += k
        goal = np.clip(rest + REACH * (hi - lo) * rng.uniform(-1, 1, len(ids)), lo, hi)
        k = min(n - t, rng.integers(*BURST))
        for s in np.linspace(0, 1, k + 1)[1:]:
            out[t] = now + s * (goal - now)
            t += 1
        now = out[t - 1].copy() if k else now
    out[:, alone] = 0.0
    return out


if __name__ == "__main__":
    import sys

    if sys.argv[1:] != ["fetch"]:
        sys.exit("python -m worlds.room3d.body fetch")
    print(fetch())
