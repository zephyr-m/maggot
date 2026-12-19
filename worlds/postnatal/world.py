"""Мир после рождения (ZEP-22): эпизод расписания матери → сцена на Pymunk → кадры.

Эпизод (worlds/postnatal/mother/schedule.py) называет одно-два понятия и событие. Здесь
это становится сценой: комната с полом и стенами, понятия — тела с массой и упругостью
своего материала (concepts.py), первое понятие делает событие, второе лежит рядом.
Физическое тело — круг по размеру понятия (силуэт рисуется точно, катится круг);
это упрощение, а не свойство мира.

События (schedule.EVENTS):
  лежит — на полу; катится — толчок вбок по полу; падает — с высоты, отскок по материалу;
  прыгает — подскоки; едет, появляется, прячется, выглядывает — ведомые (кинематические)
  движения по полу; прячется/выглядывает — за ширму / из-за ширмы.
Удары (контакты с импульсом) записываются: из них звук (sound.py). Форма — поле
расстояний сцены (shape.py). Три грани идут в один такт (ZEP-75).
Сид — dev; запечатанные 2001–2010 не принимаются.
"""

from dataclasses import dataclass, field

import numpy as np
import pymunk

from prereg.sealed import SEALED
from worlds.postnatal import picture, shape, sound
from worlds.postnatal.concepts import CONCEPTS

ROOM = 400.0  # сторона комнаты, единицы Pymunk
FLOOR = 0.12  # высота пола в долях комнаты
FPS = 20
SUB = 6  # шагов физики на кадр
GRAVITY = -900.0
RADIUS = 0.13  # радиус понятия size=1 в долях комнаты (≈ 4 пикселя кадра)
SCREEN = (0.55, FLOOR, 0.85, 0.55)  # ширма (x0, y0, x1, y1) для «прячется» и «выглядывает»
KINEMATIC = ("едет", "появляется", "прячется", "выглядывает")


@dataclass
class Scene:
    """Прожитый эпизод: три грани в один такт — кадры (T, 16, 16), звук (T, BANDS), форма
    (T, 16, 16); позиции понятий по кадрам, удары, ширма."""

    concepts: tuple
    event: str
    frames: np.ndarray
    track: np.ndarray  # (T, n понятий, 3): x, y, угол
    hits: list = field(default_factory=list)  # (кадр, импульс, понятие, обо что)
    screens: tuple = ()
    sound: np.ndarray = None
    shape: np.ndarray = None
    sharp: np.ndarray = None  # (T, 64, 64): тот же кадр для глаз сознания (ZEP-96)

    def channels(self, drop=()):
        """Три грани такта; выключенный канал (ModDrop, как в утробе) — нули, остальные те же."""
        out = {"picture": self.frames, "sound": self.sound, "shape": self.shape}
        return {k: np.zeros_like(v) if k in drop else v for k, v in out.items()}


def _path(event, t, dur):
    """Ведомое движение по полу: x(t) для кинематических событий."""
    s = min(t / (0.6 * dur), 1.0)  # доехал за 60 % эпизода и стоит
    a, b = {
        "едет": (0.42, 0.88),
        "появляется": (1.2, 0.6),
        "прячется": (0.42, 0.7),
        "выглядывает": (0.7, 0.42),
    }[event]
    return a + (b - a) * s


def _room(space):
    s = space.static_body
    w = ROOM
    for a, b in (((0, FLOOR * w), (w, FLOOR * w)), ((0, 0), (0, w)), ((w, 0), (w, w))):
        seg = pymunk.Segment(s, a, b, 1)
        seg.friction, seg.elasticity = 0.9, 0.6
        seg.collision_type = 0
        space.add(seg)


def _body(space, concept, x, y, kinematic, tag):
    r = RADIUS * concept.size * ROOM
    m = concept.mat
    if kinematic:
        body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
    else:
        mass = m.density * np.pi * (r / ROOM) ** 2 * 100
        body = pymunk.Body(mass, pymunk.moment_for_circle(mass, 0, r))
    body.position = (x * ROOM, y * ROOM)
    shape = pymunk.Circle(body, r)
    shape.elasticity, shape.friction = m.elasticity, m.friction
    shape.collision_type = tag
    space.add(body, shape)
    return body


def scene(episode_or_concepts, event=None, seconds=None, seed=0):
    """Сцена эпизода расписания (или понятий и события). Детерминирована сидом."""
    if seed in SEALED:
        raise ValueError(f"сид {seed} запечатан для подтверждения (prereg/sealed.py)")
    if event is None:
        ep = episode_or_concepts
        names, event, seconds = ep.concepts, ep.event, ep.t1 - ep.t0
    else:
        names = tuple(episode_or_concepts)
    rng = np.random.default_rng(seed)
    space = pymunk.Space()
    space.gravity = (0, GRAVITY)
    _room(space)
    concepts = [CONCEPTS[n] for n in names]
    ground = [FLOOR + RADIUS * c.size for c in concepts]
    first = concepts[0]
    x0 = {"катится": 0.15, "падает": rng.uniform(0.3, 0.7), "прыгает": rng.uniform(0.3, 0.6)}.get(event, 0.5)
    y0 = 0.85 if event == "падает" else ground[0]
    kin = event in KINEMATIC
    bodies = [_body(space, first, _path(event, 0, seconds) if kin else x0, y0, kin, 1)]
    if len(concepts) > 1:
        bodies.append(_body(space, concepts[1], 0.16 if kin else 0.85, ground[1], False, 2))
    if event == "катится":
        bodies[0].velocity = (rng.uniform(180, 260), 0)
    hits, k = [], [0]

    def post_solve(arb, _space, _data):
        if arb.is_first_contact:
            imp = float(np.linalg.norm(arb.total_impulse))
            tags = sorted(s.collision_type for s in arb.shapes)
            other = "пол" if tags[0] == 0 else names[tags[0] - 1]
            if imp > 1e-3:
                hits.append((k[0], imp, names[tags[-1] - 1], other))

    space.on_collision(post_solve=post_solve)
    n = round(seconds * FPS)
    frames, track, forms, sharps = [], [], [], []
    eye = np.random.default_rng([seed, picture.SHARP])  # свой шум чёткого кадра: кадры 16×16 те же
    screens = (SCREEN,) if event in ("прячется", "выглядывает") else ()
    for k[0] in range(n):
        t = k[0] / FPS
        if kin:
            bodies[0].position = (_path(event, t, seconds) * ROOM, ground[0] * ROOM)
        if event == "прыгает" and k[0] % FPS == 0:
            b = bodies[0]
            b.apply_impulse_at_local_point((rng.uniform(-0.2, 0.2) * b.mass * 300, b.mass * 420))
        for _ in range(SUB):
            space.step(1 / (FPS * SUB))
        row = [(b.position.x / ROOM, b.position.y / ROOM, b.angle) for b in bodies]
        track.append(row)
        things = [
            picture.Thing(c, x, y, a, RADIUS * c.size) for c, (x, y, a) in zip(concepts, row, strict=True)
        ]
        frames.append(picture.frame(things, screens, rng=rng))
        sharps.append(picture.sharp(things, screens, rng=eye))
        forms.append(shape.field(things))
    heard = sound.hear(hits, n, FPS)
    return Scene(
        tuple(names),
        event,
        np.array(frames),
        np.array(track),
        hits,
        screens,
        heard,
        np.array(forms),
        np.array(sharps),
    )
