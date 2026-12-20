"""3D-комната (ZEP-97): физика, два глаза, сетчатка, кадр эталона, удары, детерминизм."""

import importlib
import os
from pathlib import Path

import numpy as np
import pytest

import worlds.room3d
from prereg.sealed import SEALED
from worlds.postnatal import sound
from worlds.room3d import fovea
from worlds.room3d.room import FPS, RADIUS, SIZE, Room, to_parent


def _speed(room, i=0):
    return float(np.linalg.norm(room.data.qvel[6 * i : 6 * i + 3]))


def test_eyes_drawn_by_nvidia_card_even_with_screen(monkeypatch):
    """С экраном и картой NVIDIA глаза рисуются через EGL — на карте, не на встроенной графике (ZEP-143)."""
    real = Path.exists
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.delenv("MUJOCO_GL", raising=False)
    monkeypatch.setattr(Path, "exists", lambda p: str(p) == "/proc/driver/nvidia/version" or real(p))
    importlib.reload(worlds.room3d)
    assert os.environ["MUJOCO_GL"] == "egl"


def test_ball_rests_and_rolls_without_jitter():
    room = Room(["мяч"], seed=1001, real=False, body=False)
    for _ in range(2 * FPS):
        room.step()
    assert _speed(room) < 1e-3
    assert room.where("мяч")[2] == pytest.approx(RADIUS, abs=2e-3)
    start = room.where("мяч")
    room.push("мяч", (0.4, 0, 0))
    speeds = []
    for _ in range(4 * FPS):
        room.step()
        speeds.append(_speed(room))
    assert np.linalg.norm(room.where("мяч")[:2] - start[:2]) > 0.1
    assert max(np.diff(speeds[FPS // 2 :])) < 1e-3  # катится и только замедляется, без дрожи


def _centroid(img):
    red = (img[..., 0].astype(int) - img[..., 1:].astype(int).max(-1)) > 60
    rows, cols = np.nonzero(red)
    return rows.mean(), cols.mean()


def test_two_eyes_see_the_ball_in_the_center_with_stereo_shift():
    room = Room(["мяч"], seed=1001, real=False, body=False)
    eyes = room.raw()
    assert eyes.shape == (2, SIZE, SIZE, 3)
    assert eyes.dtype == np.uint8
    for e in eyes:
        r, c = _centroid(e)
        assert abs(r - SIZE / 2) < 4
        assert abs(c - SIZE / 2) < 4
    assert np.abs(eyes[0].astype(int) - eyes[1].astype(int)).mean() > 0.5  # фон сдвинут: стерео


def test_fovea_sharp_center_blurred_periphery_growing_with_days():
    room = Room(["мяч", "кубик"], seed=1001, body=False)
    raw = room.raw()[0]
    born = fovea.foveate(raw, 0)
    c = SIZE // 2
    assert np.array_equal(born[c - 2 : c + 2, c - 2 : c + 2], raw[c - 2 : c + 2, c - 2 : c + 2])

    def edge_detail(img):
        x = img.astype(float).mean(-1)
        return np.abs(np.diff(x[:8], axis=1)).mean()

    assert edge_detail(born) < edge_detail(raw)
    assert fovea.edge_sigma(120) < fovea.edge_sigma(0) / 3
    older = fovea.foveate(raw, 365)
    assert (
        np.abs(older.astype(int) - raw.astype(int)).mean() < np.abs(born.astype(int) - raw.astype(int)).mean()
    )
    assert room.eyes().shape == (2, SIZE, SIZE, 3)


def test_parent_sees_the_same_view_as_16x16_gray():
    room = Room(["мяч"], seed=1001, real=False, body=False)
    raw = room.raw()
    frame = room.parent()
    assert frame.shape == (16, 16)
    assert 0 <= frame.min() <= frame.max() <= 1
    assert np.allclose(frame, to_parent(raw))
    assert frame[8, 8] != pytest.approx(frame[15, 0])  # мяч в центре виден


def test_drop_hits_the_floor_and_sounds_like_the_2d_world():
    room = Room(["мяч"], seed=1001, real=False, body=False)
    room.drop("мяч", 0.4)
    n = 2 * FPS
    for _ in range(n):
        room.step()
    frame, imp, who, other = room.hits[0]
    assert (who, other) == ("мяч", "пол")
    assert 0 < frame < n
    assert imp > 100
    assert np.abs(sound.wave(room.hits, n, FPS)).max() > 0


def test_same_seed_same_day_and_sealed_seed_refused():
    def day(seed):
        room = Room(["мяч", "кубик"], seed=seed, body=False)
        room.push("мяч", (0.3, 0.1, 0))
        for _ in range(FPS):
            room.step()
        return room.raw(), room.hits

    (a, ha), (b, hb) = day(1001), day(1001)
    assert np.array_equal(a, b)
    assert ha == hb
    assert not np.array_equal(a, day(1002)[0])
    with pytest.raises(ValueError, match="запечатан"):
        Room(["мяч"], seed=min(SEALED))
