"""Почкование (ZEP-17, PR 3): Net2Net на 36 нед, родительская метакогниция застыла,
подсознание учится только во сне, мембрана односторонняя."""

import copy
import functools

import numpy as np
import pytest

from heads.bud import Bud, bud, deeper
from heads.meta import ConfidenceHead, collect
from heads.nest import Nest
from heads.subconscious import Subconscious
from milestones import thresholds as T
from parent.gestation import BIRTH, BUD_WEEK, dose, gestate, womb_of
from parent.mind import Cycle, rules
from parent.seeking import Seeking

SEED = T.HELDOUT_SEEDS[0]
SMALL = {"n_env": 15, "n_events": 30, "n_drift": 15, "n_waves": 15}


@functools.cache
def _grown():
    """Родительская метакогниция на 36 и 38 нед (малая утроба), метакогниция на 36 нед."""
    (_, p36), (_, p38) = gestate(SEED, womb_of(SEED, **SMALL), weeks=(BUD_WEEK, BIRTH))
    fit, test = womb_of(SEED, SEED + 100, **SMALL), womb_of(SEED, SEED + 200, **SMALL)
    p36.seeking = Seeking(p36.tau(fit))
    return p36, p38, ConfidenceHead().fit(p36, fit), fit, test


def grown():
    p36, p38, meta, fit, test = _grown()
    return copy.deepcopy(p36), p38, meta, fit, test


def test_parent_is_grown_by_budding_and_frozen_after():
    """Полная доза — к 36 нед; с 36 до 38 нед веса родительской метакогниции не меняются."""
    assert dose(BUD_WEEK) == dose(BIRTH) and dose(BUD_WEEK - 2) < dose(BUD_WEEK)
    p36, p38, *_ = grown()
    assert p36.fingerprint() == p38.fingerprint()


def test_net2net_copy_keeps_behaviour():
    """Тождественная вставка скрытого слоя и почки без шума: тот же p, что у метакогниции."""
    parent, _, meta, _, test = grown()
    nest = bud(Nest(parent, meta), parent, noise=0.0)
    cyc = Cycle(parent, nest)
    sig = [s for _, s in cyc.live(test[0]) if s is not None]
    copy_p = [s["places"]["consciousness"] for s in sig]
    assert np.allclose(copy_p, [s["confidence"] for s in sig], atol=1e-6)
    assert all(s["places"]["subconscious"] is None for s in sig)  # подсознание в моменте молчит


def test_bud_only_at_36_weeks_and_from_meta():
    parent, _, meta, *_ = grown()
    with pytest.raises(ValueError):
        bud(Nest(parent), parent)  # метакогниции нет
    parent.week = BUD_WEEK - 2
    with pytest.raises(ValueError):
        bud(Nest(parent, meta), parent)


def test_noise_breaks_symmetry():
    parent, _, meta, *_ = grown()
    nest = bud(Nest(parent, meta), parent, noise=0.01, seed=1)
    a, b = nest.places["subconscious"].bud, nest.places["consciousness"]
    assert not np.allclose(a.W1, b.W1) and not np.allclose(a.W1, np.eye(len(a.W1)))


def _toy_bud(d=4):
    return Bud(np.zeros(d), np.ones(d), np.eye(d), np.zeros(d), 0.0)


def test_subconscious_learns_only_in_sleep():
    """Днём веса подсознания не меняются, ночью меняются; пачка дня забывается."""
    sub = Subconscious(_toy_bud())
    rng = np.random.default_rng(0)
    before = sub.bud.W1.copy(), sub.bud.w.copy()
    for k in range(20):
        x = rng.normal(size=4)
        sub.observe(x, "мать", k % 5, failed=x[0] > 0)
    assert np.array_equal(sub.bud.W1, before[0]) and np.array_equal(sub.bud.w, before[1])
    sub.sleep()
    assert not np.array_equal(sub.bud.w, before[1]) and sub.day == []


def test_whole_author_is_blamed_not_single_rules():
    """Пример питча: у автора 7 правил из 10 не сбылись — ночью виноват автор целиком;
    у физики всё сбылось — её не подозревают."""
    sub = Subconscious(_toy_bud())
    rng = np.random.default_rng(1)
    for _ in range(3):  # три ночи
        for k in range(10):
            sub.observe(np.r_[1.0, rng.normal(size=3)], "мать", k, failed=k < 7)
            sub.observe(np.r_[-1.0, rng.normal(size=3)], rules.PHYSICS, 100 + k, failed=False)
        seen = sub.sleep()
    assert seen["мать"]["whole"] and seen["мать"]["fail"] > 0.5
    assert not seen[rules.PHYSICS]["suspect"]


def test_membrane_is_one_way():
    """Метакогниция видит вывод подсознания, но переписать его не может."""
    sub = Subconscious(_toy_bud())
    sub.observe(np.ones(4), "мать", 0, failed=True)
    seen = sub.sleep()
    with pytest.raises(TypeError):
        seen["мать"] = {"suspect": False}
    with pytest.raises(TypeError):
        seen["мать"]["suspect"] = False


def test_day_of_rules_reaches_subconscious_through_the_port():
    """Такт с правилами: исход правил идёт подсознанию «после кадра», ночью — выводы."""
    parent, _, meta, fit, test = grown()
    book = rules.calibrate(parent, fit[:5])
    for c in fit[:5]:
        rules.experience(book, parent, c, "утроба")
    nest = bud(Nest(parent, meta), parent)
    w0 = nest.places["subconscious"].bud.w.copy()
    cyc = Cycle(parent, nest, book=book)
    with parent.frozen():
        for c in test[:4]:
            cyc.live(c, region="утроба")
    assert nest.places["subconscious"].day
    assert np.array_equal(nest.places["subconscious"].bud.w, w0)
    seen = nest.sleep()
    assert len(seen) > 0 and not np.array_equal(nest.places["subconscious"].bud.w, w0)


def test_deeper_is_exact():
    parent, _, meta, fit, _ = grown()
    X, _, _ = collect(parent, fit[:3])
    d = deeper(meta)
    assert np.allclose([d(x)[0] for x in X], meta.prob(X), atol=1e-12)
