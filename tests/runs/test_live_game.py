"""Окно MuJoCo живой сессии (ZEP-126): луч взгляда, двойной клик мамы — мамин взгляд и объятие."""

import contextlib
from types import SimpleNamespace

import mujoco
import numpy as np

from runs import live
from runs.live.game import Game, ray
from tests.runs.test_live_room import _RoomView
from worlds.postnatal.mother import schedule
from worlds.room3d import body
from worlds.room3d.room import BABY


class _Handle:
    """Фальшивое окно launch_passive: выбор мамы — perturb.select, камера и сцена — настоящие."""

    def __init__(self, model, data, **_):
        self.model, self.data, self.running, self.synced = model, data, True, 0
        self.user_scn = mujoco.MjvScene(model, maxgeom=10)
        self.perturb, self.cam = SimpleNamespace(select=-1), mujoco.MjvCamera()

    def lock(self):
        return contextlib.nullcontext()

    def is_running(self):
        return self.running

    def sync(self):
        self.synced += 1

    def close(self):
        self.running = False


def _session():
    body.fetch()
    ep = next(e for e in schedule.make(1001, 3.0) if len(e.concepts) > 1)
    see = lambda fr: fr.reshape(len(fr), -1)  # noqa: E731 — пиксели вместо зрения 2.3
    source = live.Room3D(1001, see, real=False, glade=False)
    shown, held, opened = [], [], []

    def launch(model, data, **kw):
        opened.append(_Handle(model, data, **kw))
        return opened[-1]

    source.game = Game(lambda name: shown.append(name) or source.point(name), held.append, launch)
    return source, ep, shown, held, opened


def test_room_knows_who_mother_clicked():
    """Given комната, When мама выбрала тело, Then имя предмета, BABY — сам Maggot, пол — None."""
    body.fetch()
    room = live.room3d.Room(("мяч", "кот"), seed=7, real=False, glade=False)
    model = room.model
    ball = model.body("t0").id
    eye = model.cam_bodyid[model.camera(f"{room.prefix}левый").id]
    assert room.who(ball) == "мяч" and room.who(model.body("t1").id) == "кот"
    assert room.who(eye) == BABY and room.who(0) is None and room.who(-1) is None
    room.close()


def test_gaze_ray_ends_at_the_thing():
    """Given луч и метка мамы, When рисуем, Then капсула от глаз к предмету и розовый шар у предмета."""
    model = mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")
    scn = mujoco.MjvScene(model, maxgeom=10)
    ray(scn, np.zeros(3), np.array([0.0, 1.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    assert scn.ngeom == 2
    cap, mark = scn.geoms[0], scn.geoms[1]
    assert cap.type == mujoco.mjtGeom.mjGEOM_CAPSULE and np.allclose(cap.pos, [0, 0.5, 0])
    assert mark.type == mujoco.mjtGeom.mjGEOM_SPHERE and np.allclose(mark.pos, [0, 1, 0])
    ray(scn, np.zeros(3), np.ones(3), None)
    assert scn.ngeom == 1  # мама не показывала — без метки


def test_double_click_on_thing_is_mother_gaze_and_on_baby_is_hug():
    """Given окно MuJoCo, When мама выбрала предмет / самого Maggot, Then point(имя) / hug(True)."""
    source, ep, shown, held, opened = _session()
    view = _RoomView()
    source.show(ep, ep.t0 + 0.5, view)
    (handle,) = opened
    assert handle.synced == 1 and handle.user_scn.ngeom == 1  # луч есть, метки мамы нет
    room, other = source.room, ep.concepts[1]
    handle.perturb.select = room.model.body(f"t{room.names.index(other)}").id
    source.show(ep, ep.t0 + 1.0, view)
    assert shown == [other] and source.target == other and held == [False]
    source.show(ep, ep.t0 + 1.5, view)
    assert shown == [other] and handle.user_scn.ngeom == 2  # один клик — одно «смотри», метка у предмета
    handle.perturb.select = room.model.cam_bodyid[room.model.camera(f"{room.prefix}левый").id]
    source.show(ep, ep.t0 + 2.0, view)
    assert held == [False, True]  # обнимает, пока выбран
    handle.perturb.select = -1
    source.show(ep, ep.t0 + 2.5, view)
    assert held == [False, True, False]


def test_new_episode_reopens_window_with_same_camera_and_closed_stays_closed():
    """Given новый эпизод, When комната новая, Then окно заново, камера мамы та же; закрыла — не открываем."""
    source, ep, _, _, opened = _session()
    view = _RoomView()
    source.show(ep, ep.t0 + 0.5, view)
    opened[0].cam.azimuth, opened[0].cam.lookat[:] = 33.0, (0.1, 0.2, 0.3)
    nxt = SimpleNamespace(i=ep.i + 1, t0=ep.t0 + 10, concepts=ep.concepts[::-1], event="лежит")
    source.show(nxt, nxt.t0 + 0.5, view)
    assert len(opened) == 2 and not opened[0].running
    assert opened[1].cam.azimuth == 33.0 and np.allclose(opened[1].cam.lookat, (0.1, 0.2, 0.3))
    opened[1].close()
    source.show(ep, ep.t0 + 20, view)  # новый эпизод, окно закрыто мамой
    assert len(opened) == 2


def test_first_camera_looks_at_the_things_from_behind():
    """Given первое окно, When открылось, Then камера смотрит на середину предметов из-за его спины, близко."""
    source, ep, _, _, opened = _session()
    source.show(ep, ep.t0 + 0.5, _RoomView())
    cam, room = opened[0].cam, source.room
    mid = np.mean([room.where(n) for n in ep.concepts], 0)
    assert np.allclose(cam.lookat, mid) and cam.azimuth == 90.0 and cam.elevation == -30.0
    assert 1.2 <= cam.distance < 4.5  # ближе, чем вся поляна по умолчанию
