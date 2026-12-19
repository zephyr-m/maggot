"""Ночь после рождения (ZEP-77): подсознание переносит быструю память, эталон тот же, утроба цела."""

import copy

import numpy as np

from heads.replay import Replay, attach, dream_keys
from runs.experiments.birth import error, live
from tests.heads.week36 import grown
from worlds.postnatal import life


def test_night_frees_memory_keeps_parent_and_world_learning():
    _, p38, _, _, womb = grown()
    replay = Replay()
    kid = attach(copy.deepcopy(p38), replay)
    world = life.clips(10019, 0.5, held=False)
    day = life.clips(10010, 1.0, held=False)
    live(kid, day)
    after_day = error(kid, world)
    slots = replay.night(kid, np.random.default_rng(0))
    assert slots > 0 and len(kid.fast.K) == 0  # ночь освободила память
    assert error(kid, world) < after_day  # выученное за день не пропало, а обобщилось
    assert kid.fingerprint() == p38.fingerprint()  # эталон не учится
    assert error(kid, womb[:10]) <= 1.05 * error(p38, womb[:10])  # сны утробы берегут утробу


def test_dream_keys_look_like_fast_memory_keys():
    _, p38, _, _, _ = grown()
    k = dream_keys(p38, 40, np.random.default_rng(0))
    assert k.shape == (40, 2 * 256) and np.allclose(np.linalg.norm(k, axis=1), 1)
