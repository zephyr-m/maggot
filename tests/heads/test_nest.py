"""Места под головы (ZEP-63, веха 1.0): на 4 нед есть, молчат, основу не меняют; порт такта."""

import copy
import functools

import numpy as np
import pytest

from heads.meta import ConfidenceHead
from heads.nest import NEST_WEEK, PLACES, Nest, Place
from milestones import thresholds as T
from milestones.stage1 import m1_0_nest as m10
from parent.gestation import gestate, womb_of
from parent.mind import Cycle
from parent.parent import Parent
from parent.seeking import Seeking

SEED = T.HELDOUT_SEEDS[0]
SMALL = {"n_env": 20, "n_events": 40, "n_drift": 20, "n_waves": 20}


@functools.cache
def _week4():
    """Родительская метакогниция на 4 нед (малая утроба) с влечением и метакогницией на ней."""
    ((_, parent),) = gestate(SEED, womb_of(SEED, **SMALL), weeks=(NEST_WEEK,))
    fit, test = womb_of(SEED, SEED + 100, **SMALL), womb_of(SEED, SEED + 200, **SMALL)
    parent.seeking = Seeking(parent.tau(fit))
    return parent, ConfidenceHead().fit(parent, fit), test


def week4():
    parent, meta, test = _week4()
    return copy.deepcopy(parent), meta, test


def test_nest_week_is_the_milestone_week():
    assert NEST_WEEK == T.NEST_WEEK


def test_no_places_before_week_4():
    """Мест под головы до 4 нед нет: как мозговых пузырей до нервной трубки."""
    with pytest.raises(ValueError):
        Nest(Parent(SEED))
    ((week, young),) = gestate(SEED, womb_of(SEED, **SMALL), weeks=(0,))
    assert week == 0 == young.week
    with pytest.raises(ValueError):
        Nest(young)


def test_place_is_silent_but_has_hidden_layer():
    out, h = Place(hidden=8, seed=1)(np.ones(5))
    assert out == 0.0 and h.shape == (8,) and np.abs(h).sum() > 0


def test_places_silent_meta_same_parent_untouched():
    """Такт с местами и без них: места 2 и 3 выдают 0, p метакогниции то же, веса те же (веха 1.0)."""
    parent, meta, test = week4()
    lives = {}
    for name, heads in (("with", Nest(parent, meta, seed=SEED)), ("without", meta)):
        t = copy.deepcopy(parent)
        said = [s for c in test[:3] for _, s in Cycle(t, heads).live(c) if s is not None]
        lives[name] = t.fingerprint(), said
    (fp_with, with_), (fp_without, without) = lives["with"], lives["without"]
    assert all(set(s["places"]) == set(PLACES) for s in with_)
    places = [list(s["places"].values()) for s in with_]
    p_with, p_without = ([s["confidence"] for s in v] for v in (with_, without))
    r = m10.check(places, fp_with, fp_without, p_with, p_without, NEST_WEEK)
    assert r.passed, str(r)


def test_nest_without_meta_says_no_confidence():
    """Места есть и без метакогниции: порт отвечает p = None, такт идёт как без головы."""
    parent, _, test = week4()
    said = [s for _, s in Cycle(parent, Nest(parent)).live(test[0]) if s is not None]
    assert said and all(s["confidence"] is None for s in said)
    assert all(v == 0.0 for s in said for v in s["places"].values())
