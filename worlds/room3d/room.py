"""3D-комната после рождения (ZEP-97, питч docs/pitches/world3d.md, шаг 1): MuJoCo, два глаза.

Готовое: физика и рендер MuJoCo (DeepMind, Apache 2.0; решение Zephyr 19.12 вместо PyBullet).
Комната: пол, четыре стены, свет; понятия из 22 слов — тела с массой и трением своего
материала (concepts.MATERIALS). Форма — настоящий скан или модель Objaverse (scans.py, ZEP-98,
ZEP-103); с real=False — шар по размеру понятия (как круг в 2D-мире). Тело ToddlerBot — шаг 3 (ZEP-99).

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
from worlds.room3d import body as toddler
from worlds.room3d import fovea, meadow, ribbon, scans, water

FPS = 20
SUB = 25  # шагов физики на кадр (timestep 2 мс)
SIZE = 64  # сторона кадра глаза
EYES = 0.04  # расстояние между глазами, м (новорождённый ≈ 4 см)
HEAD = (0.0, 0.0, 0.35)  # голова сидящего малыша над полом, м
BABY = "малыш"  # имя самого Maggot для клика мамы в окне MuJoCo (ZEP-126)
HALF = 1.5  # полкомнаты, м
RADIUS = 0.05  # радиус шара понятия size=1, м
FAR = (0.45, 1.2)  # расстояние предметов от головы по полу, м
IMPULSE = 1000.0  # Н·с → единицы импульса 2D-мира (громкость в sound.py)
POND = water.Pond()  # пруд на поляне по умолчанию (Zephyr 19.12)
SETTLE = 0.5  # с физики до первого кадра: сканы оседают на пол без звука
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


def xml(concepts, places, head=True, pond=None, glade=None):
    """MJCF комнаты: пол, стены, свет, голова с двумя глазами, шары понятий на местах (None — пропуск).

    glade — пути поляны (meadow.ready()): небо, солнце, трава, дерево и луг вместо стен.
    """
    walls = "".join(
        f'<geom name="стена{k}" type="box" pos="{x} {y} 0.5" size="{sx} {sy} 0.5" rgba="0.8 0.78 0.72 1"/>'
        for k, (x, y, sx, sy) in enumerate(
            [(HALF, 0, 0.02, HALF), (-HALF, 0, 0.02, HALF), (0, HALF, HALF, 0.02), (0, -HALF, HALF, 0.02)]
        )
    )
    things = "".join(_thing(i, c, p) for i, (c, p) in enumerate(zip(concepts, places, strict=True)) if c)
    asset, floor = "", f'<geom name="пол" type="plane" size="{HALF} {HALF} 0.1" rgba="0.55 0.5 0.45 1"/>'
    if pond is not None:
        asset, floor = water.xml(pond, HALF)
    light, stat = '<light pos="0 0 2.5" dir="0 0 -1" diffuse="0.9 0.9 0.9"/>', ""
    if glade is not None:
        sky, tree, light = meadow.xml(glade)
        asset, floor = sky + asset, floor.replace('rgba="0.55 0.5 0.45 1"', 'material="трава"', 1)
        walls = meadow.meadow_ground(HALF) + tree
        stat = f'<statistic extent="{2 * HALF}" center="0 0 0.3"/>'  # ближняя плоскость глаз — как в комнате
    return f"""<mujoco model="room3d">
  <asset>{asset}</asset>
  {stat}
  <option timestep="{1 / (FPS * SUB):.4f}" integrator="implicitfast"/>
  <visual><global offwidth="{SIZE}" offheight="{SIZE}"/><quality shadowsize="0"/></visual>
  <worldbody>
    {light}
    {floor}
    {walls}
    <body name="взгляд" mocap="true" pos="0 0.5 0"/>
    {_head() if head else ""}
    {things}
  </worldbody>
</mujoco>"""


def _head():
    """Голова без тела: точка в воздухе с двумя глазами (для мира без ToddlerBot)."""
    hx, hy, hz = HEAD
    return f"""<body name="голова" mocap="true" pos="{hx} {hy} {hz}">
      <camera name="левый" pos="{-EYES / 2} 0 0" mode="targetbody" target="взгляд" fovy="60"/>
      <camera name="правый" pos="{EYES / 2} 0 0" mode="targetbody" target="взгляд" fovy="60"/>
    </body>"""


def _reach(concept, child):
    """Радиус следа понятия на полу (м): шар — его радиус, скан — половина его габарита."""
    return RADIUS * concept.size if child is None else 0.5 * float(child.compile().stat.extent)


def _place(rng, reaches, pond=None):
    """Места на полу перед головой без наложений (выборка с отказами)."""
    places = []
    for r in reaches:
        for _ in range(1000):
            d, a = rng.uniform(*FAR), rng.uniform(-1.2, 1.2)
            xy = np.array([HEAD[0] + d * np.sin(a), HEAD[1] + d * np.cos(a)])
            dry = pond is None or not pond.inside(*xy, margin=r)
            if dry and all(
                np.linalg.norm(xy - p[:2]) > r + q + 0.02 for p, q in zip(places, reaches, strict=False)
            ):
                places.append((*xy, r))
                break
        else:
            raise ValueError("предметам тесно на полу перед головой")
    return places


def _attach(spec, i, concept, child, place, lift=0.0):
    """Скан понятия в комнату: свободное тело, масса от плотности материала, трение материала."""
    body = child.body("model")
    body.add_freejoint()
    m = concept.mat
    for g in body.geoms:
        if g.contype == 0:  # видимая оболочка: не сталкивается и не весит
            g.density = 0
        else:
            g.density = m.density * 1000.0
            g.friction = [m.friction, 0.005, 0.0001]
            g.solref = [0.01, max(0.05, 1.0 - m.elasticity)]
    spec.attach(child, prefix=f"t{i}_", frame=spec.worldbody.add_frame(pos=[place[0], place[1], lift]))


def to_parent(eyes):
    """Два сырых кадра (2, 64, 64, 3) uint8 → кадр 16×16 серым для эталона (как в 2D-мире)."""
    gray = eyes.astype(np.float32).mean((0, 3)) / 255.0
    k = SIZE // picture.SIZE
    return gray.reshape(picture.SIZE, k, picture.SIZE, k).mean((1, 3))


class Room:
    """Комната с понятиями names; голова смотрит на первое. День жизни — для сетчатки.

        real — настоящие сканы (иначе шары); body — сидит ToddlerBot (иначе голова без тела);
        pond — пруд (water.Pond) или None — ровный пол; glade — поляна (meadow.py: небо, солнце, трава,
        дерево), иначе комната со стенами; mobile — первое понятие висит на нити над ногами, к нему идёт
        лента от правой ручки (ribbon.py; привязать — self.tie); pivot — точка подвеса (по умолчанию над ногами,
    вне досягаемости; для 2.7 — перед ручкой); cover(spec, место, радиус) — добавить тело над местом
    первого понятия до сборки (тряпка пряток, hide.add, ZEP-121); near — первое понятие прямо перед
    головой на near м.
    """

    def __init__(
        self,
        names,
        seed=0,
        day=0,
        real=True,
        body=True,
        pond=POND,
        glade=True,
        mobile=False,
        pivot=ribbon.PIVOT,
        cover=None,
        near=None,
    ):
        if seed in SEALED:
            raise ValueError(f"сид {seed} запечатан для подтверждения (prereg/sealed.py)")
        self.mj, self.names, self.day = mujoco, tuple(names), day
        rng = np.random.default_rng(seed)
        concepts = [CONCEPTS[n] for n in self.names]
        children = [
            mujoco.MjSpec.from_file(str(scans.model(n))) if real and n in scans.REAL else None
            for n in self.names
        ]
        reaches = [_reach(c, ch) for c, ch in zip(concepts, children, strict=True)]
        places = _place(rng, reaches, pond)
        if mobile:  # первое понятие висит перед глазами
            places[0] = ribbon.hang(pivot)
        if near is not None:  # первое понятие прямо перед головой на near м (прятки, ZEP-121)
            places[0] = (HEAD[0], HEAD[1] + near, reaches[0])
        spheres = [c if ch is None else None for c, ch in zip(concepts, children, strict=True)]
        paths = meadow.ready() if glade else None
        spec = mujoco.MjSpec.from_string(xml(spheres, places, head=not body, pond=pond, glade=paths))
        if pond is not None:
            spec.hfield("пол").userdata = water.heights(pond, HALF)
        self.pond = pond
        self._density = np.array([c.mat.density * water.RHO for c in concepts])
        self._wet = [False] * len(concepts)
        prefix = toddler.build(spec) if body else ""
        self._cams = (f"{prefix}левый", f"{prefix}правый")
        for i, (c, ch, p) in enumerate(zip(concepts, children, places, strict=True)):
            if ch is not None:
                _attach(spec, i, c, ch, p, p[2] - reaches[i])
        if cover is not None:
            cover(spec, places[0], reaches[0])
        if mobile:
            ribbon.add(spec, "t0" if children[0] is None else "t0_model", prefix, pivot)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        kind = mujoco.mjtObj.mjOBJ_BODY
        self._bodies = [
            max(
                mujoco.mj_name2id(self.model, kind, f"t{i}"),
                mujoco.mj_name2id(self.model, kind, f"t{i}_model"),
            )
            for i in range(len(self.names))
        ]
        if mobile:
            ribbon.air(self.model, self._bodies[0])
        owner = dict(zip(self._bodies, self.names, strict=True))
        self._geoms = {g: owner[b] for g, b in enumerate(self.model.geom_bodyid) if b in owner}
        self._labels = [self._label(g) for g in range(self.model.ngeom)]  # имена считаем один раз
        self._mine = np.array([lab in self.names for lab in self._labels], bool)  # кусок понятия
        self.hits, self.frame = [], 0
        self.prefix, self.motors = prefix, []
        if body:
            toddler.sit(self.model, self.data, prefix)
            self.motors = toddler.motors(self.model, prefix)
        for _ in range(round(SETTLE * FPS * SUB)):  # предметы уже лежат, когда он открывает глаза
            mujoco.mj_step(self.model, self.data)
        self._touching = set(self._contacts())  # то, что лежит с начала, не звучит
        self._eye = mujoco.Renderer(self.model, SIZE, SIZE)
        if self.names:
            self.look(self.where(self.names[0]))

    def where(self, name):
        """Центр понятия в комнате, м."""
        return self.data.xpos[self._bodies[self.names.index(name)]].copy()

    def who(self, body):
        """Чьё тело body (id в модели, клик мамы в окне MuJoCo, ZEP-126): имя понятия, BABY — сам
        Maggot (тело, на котором его глаза), иначе None (пол, стены, трава)."""
        if body <= 0:
            return None
        root = self.model.body_rootid
        for name, b in zip(self.names, self._bodies, strict=True):
            if root[b] == root[body]:
                return name
        eye = self.mj.mj_name2id(self.model, self.mj.mjtObj.mjOBJ_CAMERA, self._cams[0])
        return BABY if root[self.model.cam_bodyid[eye]] == root[body] else None

    def _joint(self, name):
        j = self.model.body_jntadr[self._bodies[self.names.index(name)]]
        return self.model.jnt_qposadr[j], self.model.jnt_dofadr[j]

    def pose(self, name, state=None):
        """Положение и скорость понятия (qpos 7, qvel 6); state — задать их (повтор чужого пути)."""
        q, v = self._joint(name)
        if state is not None:
            self.data.qpos[q : q + 7], self.data.qvel[v : v + 6] = state
            self.mj.mj_forward(self.model, self.data)
        return self.data.qpos[q : q + 7].copy(), self.data.qvel[v : v + 6].copy()

    def look(self, point):
        """Свести оба глаза на точку (вергенция)."""
        self.data.mocap_pos[0] = point
        self.mj.mj_forward(self.model, self.data)

    def gaze(self):
        """Взгляд: позы глаз [(центр, поворот 3×3)] и луч — середина глаз и точка, куда они сведены, м."""
        ids = [self.mj.mj_name2id(self.model, self.mj.mjtObj.mjOBJ_CAMERA, c) for c in self._cams]
        eyes = [(self.data.cam_xpos[i].copy(), self.data.cam_xmat[i].reshape(3, 3).copy()) for i in ids]
        target = self.model.body_mocapid[self.mj.mj_name2id(self.model, self.mj.mjtObj.mjOBJ_BODY, "взгляд")]
        return eyes, eyes[0][0] / 2 + eyes[1][0] / 2, self.data.mocap_pos[target].copy()

    def touching(self, name):
        """Чего касается понятие name сейчас: имена кусков (части тела, другие понятия, пол)."""
        return {a if b == name else b for a, b in self._contacts() if name in (a, b)}

    def push(self, name, velocity):
        """Толкнуть понятие: задать скорость центра (м/с)."""
        _, v = self._joint(name)
        self.data.qvel[v : v + 3] = velocity

    def act(self, targets):
        """Команда мозга телу: цели приводов self.motors (позиции суставов, сжатие, пальцы)."""
        self.data.ctrl[self.motors] = targets

    def tie(self, on):
        """Привязать ленту от правой ручки к мобилю (on) или снять (только с mobile)."""
        ribbon.tie(self.model, self.data, on)

    def babble(self, rng, n):
        """Моторный лепет на n кадров (body.babble): цели приводов (n, len(motors))."""
        return toddler.babble(rng, self.model, self.data, self.prefix, n)

    def drop(self, name, height, x=None, y=None):
        """Поднять понятие на высоту (м) над полом (и перенести в x, y) и отпустить."""
        q, v = self._joint(name)
        self.data.qpos[q + 2] = height
        if x is not None:
            self.data.qpos[q : q + 2] = x, y
        self.data.qvel[v : v + 6] = 0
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

    def _label(self, geom):
        """Чей кусок: понятие, иначе имя геометрии, иначе имя тела (часть ToddlerBot)."""
        named = self._geoms.get(geom) or self.mj.mj_id2name(self.model, self.mj.mjtObj.mjOBJ_GEOM, geom)
        return named or self.mj.mj_id2name(
            self.model, self.mj.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[geom]
        )

    def _contacts(self):
        """Касания понятий сейчас: {пара тел: контакт}; удар — пара тел, а не пара кусков скана."""
        now, geom = {}, self.data.contact.geom[: self.data.ncon]  # отбор массивом numpy, без цикла по всем
        for i in np.flatnonzero(self._mine[geom].any(axis=1)):
            labels = (self._labels[geom[i, 0]], self._labels[geom[i, 1]])
            now.setdefault(tuple(sorted(labels)), self.data.contact[i])
        return now

    def _water(self):
        """Силы пруда на понятия и плеск: тело впервые коснулось глади — удар «обо что» = вода."""
        if self.pond is None or not self.names:
            return
        d, b = self.data, self._bodies
        vel = np.zeros((len(b), 6))
        for k, body in enumerate(b):
            self.mj.mj_objectVelocity(self.model, d, self.mj.mjtObj.mjOBJ_BODY, body, vel[k], 0)
        mass = self.model.body_mass[b]
        d.xfrc_applied[b] = water.forces(self.pond, d.xipos[b], vel[:, 3:], vel[:, :3], mass, self._density)
        for k, name in enumerate(self.names):
            c, r = d.xipos[b[k]], (3 * mass[k] / (4 * np.pi * self._density[k])) ** (1 / 3)
            wet = bool(self.pond.inside(c[0], c[1]) and c[2] - r < 0)
            if wet and not self._wet[k] and IMPULSE * mass[k] * abs(vel[k, 5]) > QUIET:
                self.hits.append((self.frame, IMPULSE * mass[k] * abs(vel[k, 5]), name, "вода"))
            self._wet[k] = wet

    def step(self):
        """Один кадр мира: SUB шагов физики; новые контакты понятий — удары, пруд — плеск."""
        for _ in range(SUB):
            self._water()
            self.mj.mj_step(self.model, self.data)
            now = self._contacts()
            for pair in now.keys() - self._touching:
                imp = IMPULSE * self._impulse(now[pair])
                who = pair[1] if pair[1] in self.names else pair[0]
                if imp > QUIET:
                    self.hits.append((self.frame, imp, who, pair[0] if pair[1] == who else pair[1]))
            self._touching = set(now)
        self.frame += 1

    def raw(self):
        """Сырые кадры двух глаз (2, 64, 64, 3) uint8, без сетчатки."""
        out = []
        for cam in self._cams:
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
