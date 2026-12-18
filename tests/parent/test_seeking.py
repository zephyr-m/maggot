"""Базовая ценность SEEKING (ZEP-23): любопытство из ошибки родительской метакогниции, без внешней награды."""

import pickle

import numpy as np
from newborn import newborn

from milestones.thresholds import HELDOUT_SEEDS
from parent.seeking import Seeking
from worlds import scenes
from worlds.prenatal import womb

SEED = HELDOUT_SEEDS[0]
_CACHE = {}


def trained(seed):
    if seed not in _CACHE:
        _CACHE[seed] = newborn(seed).tau(womb.womb_clips(seed + 100)[:60])
    return newborn(seed), _CACHE[seed]


def test_noisy_tv_is_not_interesting():
    """Неучимый шум удивляет всегда, но прогресса не даёт; учимое интереснее."""
    rng = np.random.default_rng(0)
    sk = Seeking(tau=1.0)
    tv, learn = [], []
    for t in range(60):
        tv.append(sk.observe(3.0 + 0.3 * rng.normal(), "tv"))
        learn.append(sk.observe(3.0 * np.exp(-t / 15), "learn"))

    def v(xs):
        return np.mean([x["value"] for x in xs[10:40]])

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


def test_parent_habituates_and_wonders():
    """Родительская метакогниция из утробы: повтор одного клипа гасит ценность (быстрая память, SSA),
    невозможное событие после этого снова удивляет. Родительская метакогниция при этом не меняется."""
    t, tau = trained(SEED)
    rng = np.random.default_rng(5)
    clip = scenes.habituation_clip(rng, n_frames=16)
    sk = Seeking(tau)
    first = None
    for _rep in range(6):
        t.reset()
        t.step(clip[0])  # первый кадр без контекста не считается
        out = [sk.observe(t.step(f), "same") for f in clip[1:]]
        if first is None:
            first = np.mean([o["surprise"] for o in out])
    assert np.mean([o["surprise"] for o in out]) < 0.1 * first
    assert out[-1]["value"] < 0.05 and out[-1]["drive"] > 0.5

    _possible, impossible, ev = scenes.voe_pair("vanish", rng)
    t.learning = False
    t.reset()
    seen = [sk.observe(t.step(f), "vanish") for f in impossible][ev:]
    assert max(o["surprise"] for o in seen) > 1.0
    assert sk.drive < out[-1]["drive"]


def test_seeking_survives_checkpoint():
    """Родительская метакогниция с влечением сохраняется в чекпоинт прогона (pickle) и продолжает с того же места."""
    sk = Seeking(tau=1.0)
    for e in (2.0, 1.5, 1.0, 0.8, 0.6):
        sk.observe(e, "a")
    back = pickle.loads(pickle.dumps(sk))
    assert back.observe(0.5, "a") == sk.observe(0.5, "a")


def test_pain_lowers_value_not_drive():
    """«Больно» (ZEP-44): ценность кадра ниже ровно на валентность при том же SEEKING;
    влечение и прогресс боль не трогает."""
    calm, hurt = Seeking(tau=1.0), Seeking(tau=1.0)
    for e in (3.0, 2.0, 1.5, 1.0, 0.8):
        a, b = calm.observe(e, "r"), hurt.observe(e, "r", valence=-1.5)
        assert b["value"] == a["value"] - 1.5 and b["valence"] == -1.5 and a["valence"] == 0.0
        assert b["drive"] == a["drive"] and b["progress"] == a["progress"]
