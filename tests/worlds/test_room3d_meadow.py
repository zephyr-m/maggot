"""Поляна 3D-мира (ZEP-104): трава, дерево, вода, небо с облаками и солнце видны глазам."""

import mujoco
import numpy as np
import pytest

from worlds.room3d import meadow
from worlds.room3d.room import SIZE, Room


def _seen(room, point):
    """Имена геомов в кадре левого глаза, смотрящего на point; None — небо."""
    room.look(point)
    room._eye.enable_segmentation_rendering()
    room._eye.update_scene(room.data, room._cams[0])
    ids = np.unique(room._eye.render()[..., 0])
    room._eye.disable_segmentation_rendering()
    return {None if g < 0 else mujoco.mj_id2name(room.model, mujoco.mjtObj.mjOBJ_GEOM, g) for g in ids}


def test_missing_or_broken_assets_are_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="не скачана"):
        meadow.ready(tmp_path)


def test_eyes_see_grass_tree_water_and_sky():
    room = Room([], seed=1001, body=False)
    x, y = meadow.TREE
    assert {"крона", None} <= _seen(room, (x, y, 1.0))  # дерево на фоне неба
    near = _seen(room, (room.pond.x, room.pond.y, 0.0))
    assert "вода" in near
    assert near & {"пол", "луг0"}  # трава вокруг пруда
    assert room.model.ngeom > 0
    assert room.raw().shape == (2, SIZE, SIZE, 3)


def _sky_toward(room, direction):
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (0, 0, 1)
    cam.distance = 0.01
    cam.azimuth = np.degrees(np.arctan2(direction[1], direction[0]))
    cam.elevation = np.degrees(np.arcsin(direction[2]))
    room._eye.update_scene(room.data, cam)
    return room._eye.render().astype(float)


def test_sky_has_clouds_and_the_sun_shines_from_its_place():
    room = Room([], seed=1001, body=False)
    sun = np.array(meadow.SUN)
    assert np.allclose(sun, meadow._sun(), atol=1e-3)  # солнце панорамы, а не выдуманное
    toward, away = _sky_toward(room, sun), _sky_toward(room, sun * (-1, -1, 1))
    assert toward.mean() > away.mean() + 20  # солнце на небе там, откуда светит свет
    assert away.std() > 10  # облака: небо не однотонное
    light = (room.model.light_type == mujoco.mjtLightType.mjLIGHT_DIRECTIONAL).nonzero()[0]
    assert len(light) == 1
    assert np.allclose(room.model.light_dir[light[0]], -sun / np.linalg.norm(sun), atol=1e-3)


def test_room_without_glade_keeps_walls():
    room = Room([], seed=1001, body=False, glade=False)
    names = {mujoco.mj_id2name(room.model, mujoco.mjtObj.mjOBJ_GEOM, g) for g in range(room.model.ngeom)}
    assert "стена0" in names
    assert "крона" not in names


def test_grass_looks_green_to_the_eye_not_like_a_desert():
    room = Room([], seed=1001, body=False)
    room.look((0.0, 1.5, 0.0))
    ground = room.raw()[0][40:].reshape(-1, 3).astype(float).mean(0)  # низ кадра — трава у ног
    assert ground[1] > ground[0] + 15
    assert ground[1] > ground[2] + 30
