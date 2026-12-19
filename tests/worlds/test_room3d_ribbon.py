"""Мобиль и лента на ручке (ZEP-105): висит, рывок привязанной ручки качает, снятая лента — нет."""

import numpy as np
import pytest

from worlds.room3d import body, ribbon
from worlds.room3d.room import FPS, Room

TOY = "птичка"


@pytest.fixture(scope="module")
def fetched():
    return body.fetch()


def _wave(room, frames=FPS):
    """Взмах правым плечом вниз и назад, потом покой; путь игрушки по кадрам."""
    rest = room.data.ctrl[room.motors].copy()
    goal = rest.copy()
    goal[[room.model.actuator(a).name for a in room.motors].index(f"{room.prefix}right_shoulder_pitch")] -= (
        0.3
    )
    path = []
    for k in range(frames):
        room.act(goal if k < 3 else rest)
        room.step()
        path.append(room.where(TOY))
    return np.array(path)


def test_toy_hangs_still_in_front_of_eyes(fetched):
    room = Room([TOY], seed=1001, real=False, pond=None, glade=False, mobile=True)
    assert room.where(TOY) == pytest.approx(ribbon.hang(), abs=0.01)
    for _ in range(FPS):
        room.step()
    assert room.where(TOY) == pytest.approx(ribbon.hang(), abs=0.01)
    assert not room.hits  # висит, ни обо что не бьётся


def test_tied_wave_swings_toy_untied_does_not(fetched):
    room = Room([TOY], seed=1001, real=False, pond=None, glade=False, mobile=True)
    loose = _wave(room)
    assert np.ptp(loose, axis=0).max() < 1e-3  # лента не привязана: ручка игрушку не трогает
    room.tie(True)
    tied = _wave(room)
    assert np.ptp(tied, axis=0).max() > 0.01  # привязана: взмах качает
    room.tie(False)
    for _ in range(5 * FPS):
        room.step()
    still = _wave(room)
    assert np.ptp(still, axis=0).max() < 2e-3  # сняли ленту: качание погасло, взмах не доходит


def test_pose_replays_path(fetched):
    room = Room([TOY], seed=1001, real=False, pond=None, glade=False, mobile=True)
    q, v = room.pose(TOY)
    q2 = q.copy()
    q2[:3] += 0.01
    room.pose(TOY, (q2, v))
    assert room.where(TOY) == pytest.approx(q2[:3])


def test_body_meshes_simplified_for_eyes(fetched):
    room = Room([], seed=1001, glade=False)
    m = room.model
    faces = sum(
        int(m.mesh_facenum[m.geom_dataid[g]])
        for g in range(m.ngeom)
        if m.geom_group[g] == 2 and m.geom_dataid[g] >= 0
    )
    assert faces < 200_000  # в чертежах ≈1,4 млн
