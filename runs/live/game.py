"""Окно MuJoCo (ZEP-126): живая сессия как 3D-игра — та же комната, что видят его глаза (сканы
GSO/Objaverse, поляна, тело ToddlerBot), свободная камера мышью и жёлтый луч его взгляда.

Готовое окно — mujoco.viewer.launch_passive: оно рисует в своём потоке, мы шагаем мир сами и зовём
sync(). Двойной клик по предмету — мамин взгляд (тот же point, что клик во вкладке браузера, ZEP-114),
по самому Maggot — объятие, пока он выбран (тот же hug, ZEP-115). Комната новая на каждый эпизод:
окно открывается заново, камера мамы остаётся, где была.
"""

import contextlib

import mujoco
import mujoco.viewer
import numpy as np

from worlds.room3d.room import BABY

RAY = np.array([1.0, 0.78, 0.0, 1.0], np.float32)  # жёлтый луч взгляда, как в Rerun
MARK = np.array([1.0, 0.31, 0.63, 0.7], np.float32)  # розовая метка маминого взгляда, как в Rerun
WIDTH = 0.006  # толщина луча, м
DOT = 0.05  # радиус метки, м
DIM = 0.25  # во сне свет в окне — четверть (ZEP-134)
VIEW = (90.0, -30.0, 1.2)  # первая камера: из-за его спины (азимут к +y), сверху под 30°, не ближе 1.2 м


def ray(scn, origin, point, where):
    """Луч взгляда (капсула mjv_connector) и метка у предмета мамы (where; None — без неё) в scn."""
    scn.ngeom = 0
    _add(scn, mujoco.mjtGeom.mjGEOM_CAPSULE, RAY, origin, 0.0)
    mujoco.mjv_connector(scn.geoms[0], mujoco.mjtGeom.mjGEOM_CAPSULE, WIDTH, origin, point)
    if where is not None:
        _add(scn, mujoco.mjtGeom.mjGEOM_SPHERE, MARK, where, DOT)


def _add(scn, kind, rgba, pos, size):
    geom = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(geom, kind, np.full(3, size), np.asarray(pos, float), np.eye(3).ravel(), rgba)
    scn.ngeom += 1


def aim(cam, room):
    """Первая камера мамы — на предметы эпизода из-за его спины: все видны крупно, а не точками
    с 4.5 м (свободная камера MuJoCo по умолчанию смотрит на всю поляну)."""
    things = np.array([room.where(n) for n in room.names]).reshape(-1, 3)
    cam.azimuth, cam.elevation, near = VIEW
    cam.lookat[:] = things.mean(0) if len(things) else 0.0
    cam.distance = max(near, 2.0 * float(np.ptp(things[:, :2], 0).max(initial=0.0)))


class Game:
    """Окно MuJoCo для мамы: show(комната, луч, куда показала) после каждого шага мира."""

    def __init__(self, point, hug, launch=mujoco.viewer.launch_passive):
        self.point, self.hug, self.launch = point, hug, launch
        self.room = self.handle = None
        self.chosen = None  # кого мама выбрала последним: имя, BABY или None
        self.light = None  # свет окна до сна (ZEP-134)

    def show(self, room, origin, point, where):
        if room is not self.room:
            if self.handle is not None and not self.handle.is_running():
                return  # мама закрыла окно — разговор идёт дальше без него
            self._open(room)
        handle = self.handle
        if not handle.is_running():
            return
        with handle.lock():
            ray(handle.user_scn, origin, point, where)
            who = room.who(handle.perturb.select)
        handle.sync()
        if who != self.chosen:
            self.chosen = who
            self.hug(who == BABY)
            if who not in (None, BABY):
                self.point(who)

    def _open(self, room):
        old = self.handle
        self.room, self.chosen = room, None
        self.handle = self.launch(room.model, room.data, show_left_ui=False, show_right_ui=False)
        if old is None:
            aim(self.handle.cam, room)
            return
        cam, was = self.handle.cam, old.cam  # свободная камера мамы — та же в новом эпизоде
        cam.azimuth, cam.elevation, cam.distance = was.azimuth, was.elevation, was.distance
        cam.lookat[:] = was.lookat
        old.close()

    def lock(self):
        """Замок окна: шагать мир и менять модель можно только под ним — окно рисует те же данные в
        своём потоке (документация MuJoCo, passive viewer: viewer.lock()). Окна нет — замок пустой."""
        handle = self.handle
        return handle.lock() if handle is not None and handle.is_running() else contextlib.nullcontext()

    def sleep(self, on):
        """Спит (ZEP-134): свет в окне гаснет до DIM, проснулся — как было."""
        if self.room is None:
            return
        light = self.room.model.vis.headlight
        with self.lock():
            if on:
                self.light = light.diffuse.copy(), light.ambient.copy()
                light.diffuse[:], light.ambient[:] = self.light[0] * DIM, self.light[1] * DIM
            elif self.light is not None:
                light.diffuse[:], light.ambient[:] = self.light
        if self.handle is not None and self.handle.is_running():
            self.handle.sync()

    def close(self):
        if self.handle is not None:
            self.handle.close()
