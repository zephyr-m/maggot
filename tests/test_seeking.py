"""Базовая ценность SEEKING (ZEP-23): любопытство из ошибки ствола, без внешней награды."""
import copy

import numpy as np

from milestones import stimuli
from milestones.thresholds import HELDOUT_SEEDS
from trunk import Trunk, womb
from trunk.seeking import Seeking, womb_tau

SEED = HELDOUT_SEEDS[0]
_CACHE = {}


def trained(seed):
    if seed not in _CACHE:
        t = Trunk(seed).fit(womb.womb_clips(seed))
        _CACHE[seed] = (t, womb_tau(t, womb.womb_clips(seed + 100)[:60]))
    t, tau = _CACHE[seed]
    return copy.deepcopy(t), tau


def test_noisy_tv_is_not_interesting():
    """Неучимый шум удивляет всегда, но прогресса не даёт; учимое интереснее."""
    rng = np.random.default_rng(0)
    sk = Seeking(tau=1.0)
    tv, learn = [], []
    for t in range(60):
        tv.append(sk.observe(3.0 + 0.3 * rng.normal(), "tv"))
        learn.append(sk.observe(3.0 * np.exp(-t / 15), "learn"))
    v = lambda xs: np.mean([x["value"] for x in xs[10:40]])
    assert v(learn) > 2 * v(tv)
    assert np.mean([x["surprise"] for x in tv[10:40]]) > np.mean([x["surprise"] for x in learn[10:40]])
    assert np.mean([x["value"] for x in tv[-10:]]) < 0.2


def test_boredom_then_novelty():
    """Привычное → ценность к нулю, влечение растёт; новое → удивление, влечение падает."""
    sk = Seeking(tau=1.0)
    for _ in range(80):
        out = sk.observe(0.01, "home")
    assert out["value"] < 0.01 and out["drive"] > 0.9
    out = sk.observe(5.0, "new")
    assert out["surprise"] == 5.0 and out["value"] >= 5.0 and out["drive"] < 0.1


def test_interest_points_to_learning_region():
    sk = Seeking(tau=1.0)
    for t in range(20):
        sk.observe(1.0, "flat")
        sk.observe(2.0 - 0.08 * t, "falling")
    assert sk.interest() == "falling"


def test_trunk_habituates_and_wonders():
    """Ствол из утробы: повтор одного клипа гасит ценность (быстрая память, SSA),
    невозможное событие после этого снова удивляет. Ствол при этом не меняется."""
    t, tau = trained(SEED)
    rng = np.random.default_rng(5)
    clip = stimuli.habituation_clip(rng, n_frames=16)
    sk = Seeking(tau)
    first = None
    for rep in range(6):
        t.reset()
        t.step(clip[0])                              # первый кадр без контекста не считается
        out = [sk.observe(t.step(f), "same") for f in clip[1:]]
        if first is None:
            first = np.mean([o["surprise"] for o in out])
    assert np.mean([o["surprise"] for o in out]) < 0.1 * first
    assert out[-1]["value"] < 0.05 and out[-1]["drive"] > 0.5

    possible, impossible, ev = stimuli.voe_pair("vanish", rng)
    t.learning = False
    t.reset()
    seen = [sk.observe(t.step(f), "vanish") for f in impossible][ev:]
    assert max(o["surprise"] for o in seen) > 1.0
    assert sk.drive < out[-1]["drive"]
