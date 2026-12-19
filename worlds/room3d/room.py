"""3D-комната после рождения (ZEP-97, питч docs/pitches/world3d.md, шаг 1): MuJoCo, два глаза.

Готовое: физика и рендер MuJoCo (DeepMind, Apache 2.0; решение Zephyr 19.12 вместо PyBullet).
Комната: пол, четыре стены, свет; понятия из 22 слов — тела с массой и трением своего
материала (concepts.MATERIALS). Пока форма — шар по размеру понятия (как круг в 2D-мире);
настоящие сканы — шаг 2 питча (ZEP-98), тело ToddlerBot — шаг 3 (ZEP-99).

Голова сидит над полом; на ней два глаза — две камеры на расстоянии EYES (≈4 см, как у
новорождённого), обе сводятся на точку взгляда (вергенция, MuJoCo camera mode="targetbody").
Глаза отдают сырые кадры RGB 64×64 (мозг сам учит обработку, Zephyr 19.12), через сетчатку
(fovea.py). Родительская метакогниция видит тот же вид, сжатый в 16×16 серым, как в 2D-мире.
Удары (начало контакта) пишутся как в 2D: (кадр, импульс, кто, обо что) — из них тот же звук
(worlds/postnatal/sound.py). Сид — dev; запечатанные (prereg/sealed.py) не принимаются.
"""

import mujoco
import numpy as np

from prereg.sealed import SEALED
from worlds.postnatal import picture
from worlds.postnatal.concepts import CONCEPTS
from worlds.room3d import fovea

FPS = 20
SUB = 25  # шагов физики на кадр (timestep 2 мс)
SIZE = 64  # сторона кадра глаза
EYES = 0.04  # расстояние между глазами, м (новорождённый ≈ 4 см)
HEAD = (0.0, 0.0, 0.35)  # голова сидящего малыша над полом, м
HALF = 1.5  # полкомнаты, м
RADIUS = 0.05  # радиус шара понятия size=1, м
FAR = (0.35, 0.9)  # расстояние предметов от головы по полу, м
IMPULSE = 1000.0  # Н·с → единицы импульса 2D-мира (громкость в sound.py)
QUIET = 1e-3  # импульс ниже — не удар (в единицах 2D, как sound.QUIET)
RGB = {  # цвет материала, сырые пиксели (сканы с текстурами — ZEP-98)
    "резина": (0.85, 0.2, 0.2),
    "дерево": (0.6, 0.4, 0.2),
    "пластик": (0.2, 0.5, 0.9),
    "мех": (0.55, 0.45, 0.35),
    "ткань": (0.8, 0.7, 0.85),
    "металл": (0.75, 0.75, 0.8),
    "стекло": (0.7, 0.9, 0.95),
    "еда": (0.9, 0.6, 0.1),
    "бумага": (0.95, 0.95, 0.9),
    "живое": (0.5, 0.35, 0.25),
}


def _thing(i, concept, pos):
    m = concept.mat
    r = RADIUS * concept.size
    mass = m.density * 1000.0 * 4 / 3 * np.pi * r**3
    damp = max(0.05, 1.0 - m.elasticity)
    rgb = " ".join(f"{v:.2f}" for v in RGB[m.name])
    x, y, z = pos
    return (
        f'<body name="t{i}" pos="{x:.4f} {y:.4f} {z:.4f}"><freejoint/>'
        f'<geom name="t{i}" type="sphere" size="{r:.4f}" mass="{mass:.5f}" rgba="{rgb} 1" condim="6" '
        f'friction="{m.friction:.2f} 0.005 0.0001" solref="0.01 {damp:.2f}"/></body>'
    )


def xml(concepts, places):
    """MJCF комнаты: пол, стены, свет, голова с двумя глазами, предметы на местах."""
    walls = "".join(
        f'<geom name="стена{k}" type="box" pos="{x} {y} 0.5" size="{sx} {sy} 0.5" rgba="0.8 0.78 0.72 1"/>'
        for k, (x, y, sx, sy) in enumerate(
            [(HALF, 0, 0.02, HALF), (-HALF, 0, 0.02, HALF), (0, HALF, HALF, 0.02), (0, -HALF, HALF, 0.02)]
        )
    )
    things = "".join(_thing(i, c, p) for i, (c, p) in enumerate(zip(concepts, places, strict=True)))
    hx, hy, hz = HEAD
    return f"""<mujoco model="room3d">
  <option timestep="{1 / (FPS * SUB):.4f}"/>
  <visual><global offwidth="{SIZE}" offheight="{SIZE}"/><quality shadowsize="0"/></visual>
  <worldbody>
    <light pos="0 0 2.5" dir="0 0 -1" diffuse="0.9 0.9 0.9"/>
    <geom name="пол" type="plane" size="{HALF} {HALF} 0.1" rgba="0.55 0.5 0.45 1"/>
    {walls}
    <body name="взгляд" mocap="true" pos="0 0.5 0"/>
    <body name="голова" mocap="true" pos="{hx} {hy} {hz}">
      <camera name="левый" pos="{-EYES / 2} 0 0" mode="targetbody" target="взгляд" fovy="60"/>
      <camera name="правый" pos="{EYES / 2} 0 0" mode="targetbody" target="взгляд" fovy="60"/>
    </body>
    {things}
  </worldbody>
</mujoco>"""


def to_parent(eyes):
    """Два сырых кадра (2, 64, 64, 3) uint8 → кадр 16×16 серым для эталона (как в 2D-мире)."""
    gray = eyes.astype(np.float32).mean((0, 3)) / 255.0
    k = SIZE // picture.SIZE
    return gray.reshape(picture.SIZE, k, picture.SIZE, k).mean((1, 3))


class Room:
    """Комната с понятиями names; голова смотрит на первое. День жизни — для сетчатки."""

    def __init__(self, names, seed=0, day=0):
        if seed in SEALED:
            raise ValueError(f"сид {seed} запечатан для подтверждения (prereg/sealed.py)")
        self.mj, self.names, self.day = mujoco, tuple(names), day
        rng = np.random.default_rng(seed)
        concepts = [CONCEPTS[n] for n in self.names]
        places = []
        for c in concepts:
            d, a = rng.uniform(*FAR), rng.uniform(-0.6, 0.6)
            places.append((HEAD[0] + d * np.sin(a), HEAD[1] + d * np.cos(a), RADIUS * c.size))
        self.model = mujoco.MjModel.from_xml_string(xml(concepts, places))
        self.data = mujoco.MjData(self.model)
        self._geoms = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"t{i}"): n
            for i, n in enumerate(self.names)
        }
        self._touching, self.hits, self.frame = set(), [], 0
        mujoco.mj_forward(self.model, self.data)
        self._eye = mujoco.Renderer(self.model, SIZE, SIZE)
        if self.names:
            self.look(self.where(self.names[0]))

    def where(self, name):
        """Центр понятия в комнате, м."""
        return self.data.xpos[
            self.mj.mj_name2id(self.model, self.mj.mjtObj.mjOBJ_BODY, f"t{self.names.index(name)}")
        ].copy()

    def look(self, point):
        """Свести оба глаза на точку (вергенция)."""
        self.data.mocap_pos[0] = point
        self.mj.mj_forward(self.model, self.data)

    def push(self, name, velocity):
        """Толкнуть понятие: задать скорость центра (м/с)."""
        i = self.names.index(name)
        self.data.qvel[6 * i : 6 * i + 3] = velocity

    def drop(self, name, height):
        """Поднять понятие на высоту (м) над полом и отпустить."""
        i = self.names.index(name)
        self.data.qpos[7 * i + 2] = height
        self.data.qvel[6 * i : 6 * i + 6] = 0
        self.mj.mj_forward(self.model, self.data)

    def _impulse(self, con):
        """Импульс удара в начале контакта: приведённая масса × скорость сближения по нормали."""
        ids = [self.model.geom_bodyid[g] for g in (con.geom1, con.geom2)]
        vel, mass = [], []
        for b in ids:
            v = np.zeros(6)
            self.mj.mj_objectVelocity(self.model, self.data, self.mj.mjtObj.mjOBJ_BODY, b, v, 0)
            vel.append(v[3:])
            mass.append(self.model.body_mass[b] if b else np.inf)
        red = 1.0 / sum(1.0 / m for m in mass)
        return red * abs(float(np.dot(vel[0] - vel[1], con.frame[:3])))

    def step(self):
        """Один кадр мира: SUB шагов физики; новые контакты понятий — удары."""
        for _ in range(SUB):
            self.mj.mj_step(self.model, self.data)
            now = {}
            for con in self.data.contact[: self.data.ncon]:
                pair = tuple(sorted((con.geom1, con.geom2)))
                if any(g in self._geoms for g in pair):
                    now[pair] = con
            for pair in now.keys() - self._touching:
                imp = IMPULSE * self._impulse(now[pair])
                who = [self._geoms[g] for g in pair if g in self._geoms]
                other = [
                    self._geoms.get(g, self.mj.mj_id2name(self.model, self.mj.mjtObj.mjOBJ_GEOM, g))
                    for g in pair
                ]
                if imp > QUIET:
                    self.hits.append(
                        (self.frame, imp, who[-1], other[0] if other[0] != who[-1] else other[1])
                    )
            self._touching = set(now)
        self.frame += 1

    def raw(self):
        """Сырые кадры двух глаз (2, 64, 64, 3) uint8, без сетчатки."""
        out = []
        for cam in ("левый", "правый"):
            self._eye.update_scene(self.data, cam)
            out.append(self._eye.render().copy())
        return np.stack(out)

    def eyes(self):
        """Что видят два глаза через сетчатку этого дня: (2, 64, 64, 3) uint8."""
        return np.stack([fovea.foveate(e, self.day) for e in self.raw()])

    def parent(self):
        """Кадр эталона 16×16 серым (тот же вид, без сетчатки)."""
        return to_parent(self.raw())

    def close(self):
        self._eye.close()
