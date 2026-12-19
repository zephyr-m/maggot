"""Пруд (ZEP-104, решение Zephyr «пруд с плавучестью»): лёгкое плавает, тяжёлое тонет, плеск."""

import numpy as np
import pytest

from worlds.postnatal import sound
from worlds.room3d import scans, water
from worlds.room3d.room import FPS, POND, Room


@pytest.fixture(scope="module")
def fetched():
    return scans.fetch()


def test_light_floats_heavy_sinks_and_splash_sounds(fetched):
    room = Room(["мишка", "часы"], seed=1001, body=False)
    room.drop("мишка", 0.15, POND.x - 0.1, POND.y)
    room.drop("часы", 0.15, POND.x + 0.1, POND.y)
    for _ in range(4 * FPS):
        room.step()
    bear, clock = room.where("мишка"), room.where("часы")
    assert POND.inside(bear[0], bear[1])
    assert POND.inside(clock[0], clock[1])
    assert bear[2] > -0.03  # мех легче воды: держится у глади
    assert clock[2] < -POND.depth / 2  # металл тяжелее: на дне
    qv = room.data.qvel
    assert max(np.abs(qv[0:3]).max(), np.abs(qv[6:9]).max()) < 0.05  # успокоились, без дрожи
    assert max(np.abs(qv[3:6]).max(), np.abs(qv[9:12]).max()) < 0.5  # мишка разве что покачивается
    splashes = [h for h in room.hits if h[3] == "вода"]
    assert {h[2] for h in splashes} == {"мишка", "часы"}
    assert np.abs(sound.wave(splashes, 4 * FPS, FPS)).max() > 0


def test_things_are_never_placed_in_the_pond_and_floor_is_flat_elsewhere():
    for seed in range(1001, 1011):
        room = Room(["мяч", "кубик", "утка"], seed=seed, real=False, body=False)
        for n in room.names:
            x, y, z = room.where(n)
            assert not POND.inside(x, y)
            assert z > 0
    g = water.ground(POND, 1.5)
    assert g.min() == pytest.approx(-POND.depth, abs=0.01)
    assert g.max() == 0


def test_forces_are_zero_outside_and_archimedes_inside():
    m, rho = np.array([1.0, 1.0]), np.array([500.0, 500.0])
    r = (3 * 1.0 / (4 * np.pi * 500.0)) ** (1 / 3)
    centers = np.array([[0.0, 0.0, 0.0], [POND.x, POND.y, -r]])  # второй целиком под водой
    f = water.forces(POND, centers, np.zeros((2, 3)), np.zeros((2, 3)), m, rho)
    assert np.all(f[0] == 0)
    assert f[1, 2] == pytest.approx(2 * 9.81, rel=1e-6)  # вытеснил вдвое больше своей массы
    no_pond = Room(["мяч"], seed=1001, real=False, body=False, pond=None)
    assert no_pond.model.nhfield == 0
