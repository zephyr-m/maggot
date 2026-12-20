"""Прятки в 3D-комнате (ZEP-121, питч docs/pitches/permanence.md, шаг 1): тряпка накрывает игрушку.

Готовое: схема «нарушения ожидания» (violation of expectation) Baillargeon (1987): младенец 3–5 мес
видит, как предмет скрывают, а потом видит возможный или невозможный исход; удивление — дольше
смотрит. Здесь три пробы с одной и той же игрушкой на одном месте:
  possible   — игрушку накрыли, подождали, подняли: она на месте;
  impossible — накрыли, под тряпкой игрушку тайно убрали, подняли: пусто;
  control    — игрушки не было с начала (убрана до первого кадра), тряпка накрыла пустое место.
Тряпка — колпак из ткани (пять тонких стенок без дна, движется рукой мамы: mocap-тело MuJoCo):
предмет под ним не виден ни с какой стороны. Глаза в пробе сведены на место пряток — туда смотрит
и мама; что мозг ждёт под тряпкой, решает он сам (шаг 2–3 питча), сцена его не подсказывает.
"""

import mujoco
import numpy as np

from worlds.room3d import room as room3d

KINDS = ("possible", "impossible", "control")
CLOTH = (0.8, 0.7, 0.85)  # цвет ткани (как «ткань» в room.RGB)
WALL = 0.004  # толщина ткани, м
UP = 0.45  # высота тряпки над полом, когда игрушка видна, м
PHASES = {"show": 1.0, "cover": 0.5, "wait": 3.0, "lift": 0.5, "look": 2.0}  # с (Г1 питча: ждать 3 с)
NEAR = 0.3  # м: игрушка прямо перед малышом, на расстоянии руки (у Baillargeon — на столике перед ним)
DAY = 120  # день жизни: сетчатка 4 мес — возраст вехи (spec/mental_age.md)
AWAY = (room3d.HALF * 0.9, -room3d.HALF * 0.9)  # куда убирают игрушку: за спину, глаза туда не видят


def add(spec, place, reach):
    """Колпак-тряпка над местом place (x, y, …) для игрушки радиуса reach. Отдаёт (полуширина, высота)."""
    half, tall = max(0.08, 1.4 * reach), max(0.12, 2.6 * reach)
    body = spec.worldbody.add_body(name="тряпка", mocap=True, pos=[place[0], place[1], UP])
    rgba = [*CLOTH, 1.0]
    walls = [  # (центр, полуразмеры): крыша и четыре стены, дна нет
        ((0, 0, tall), (half, half, WALL)),
        ((half, 0, tall / 2), (WALL, half, tall / 2)),
        ((-half, 0, tall / 2), (WALL, half, tall / 2)),
        ((0, half, tall / 2), (half, WALL, tall / 2)),
        ((0, -half, tall / 2), (half, WALL, tall / 2)),
    ]
    for pos, size in walls:
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size, rgba=rgba, contype=0, conaffinity=0)
    return half, tall


def _mocap(room):
    body = room.mj.mj_name2id(room.model, room.mj.mjtObj.mjOBJ_BODY, "тряпка")
    return room.model.body_mocapid[body]


def lower(room, height):
    """Тряпка на высоте height (м) низом над полом (0 — накрыла)."""
    room.data.mocap_pos[_mocap(room)][2] = height
    room.mj.mj_forward(room.model, room.data)


def vanish(room, name):
    """Игрушку тайно убрали за спину малыша (поза — неподвижно на полу)."""
    q, _ = room.pose(name)
    room.pose(name, (np.r_[AWAY, q[2:]], np.zeros(6)))


def trial(kind, seed, thing="чашка", **room):
    """Проба пряток: кадры двух глаз (T, 2, 64, 64, 3) uint8 и фаза каждого кадра (список имён PHASES).

    room — как у room3d.Room (real, body, glade…); тряпка — над местом игрушки."""
    if kind not in KINDS:
        raise ValueError(f"проба {kind!r}: есть только {KINDS}")
    r = room3d.Room([thing], seed=seed, cover=add, **{"near": NEAR, "day": DAY} | room)
    spot = r.where(thing)
    if kind == "control":
        vanish(r, thing)
    r.look(spot)
    frames, phases = [], []
    for phase, seconds in PHASES.items():
        n = round(seconds * room3d.FPS)
        for i in range(n):
            if phase == "cover":
                lower(r, UP * (1 - (i + 1) / n))
            if phase == "lift":
                lower(r, UP * (i + 1) / n)
            if phase == "wait" and i == n // 2 and kind == "impossible":
                vanish(r, thing)
            r.step()
            r.look(spot)
            frames.append(r.eyes())
            phases.append(phase)
    r.close()
    return np.stack(frames), phases
