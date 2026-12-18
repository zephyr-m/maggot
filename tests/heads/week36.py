"""Родительская метакогниция на 36 и 38 нед (малая утроба) и метакогниция на ней — один раз на процесс."""

import copy
import functools

from heads.meta import ConfidenceHead
from milestones import thresholds as T
from parent.gestation import BIRTH, BUD_WEEK, gestate, womb_of
from parent.seeking import Seeking

SEED = T.HELDOUT_SEEDS[0]
SMALL = {"n_env": 15, "n_events": 30, "n_drift": 15, "n_waves": 15}


@functools.cache
def _grown():
    (_, p36), (_, p38) = gestate(SEED, womb_of(SEED, **SMALL), weeks=(BUD_WEEK, BIRTH))
    fit, test = womb_of(SEED, SEED + 100, **SMALL), womb_of(SEED, SEED + 200, **SMALL)
    p36.seeking = Seeking(p36.tau(fit))
    return p36, p38, ConfidenceHead().fit(p36, fit), fit, test


def grown():
    """(родительская метакогниция на 36 нед — копия, она же на 38 нед, метакогниция, утроба для
    настройки, отложенная утроба)."""
    p36, p38, meta, fit, test = _grown()
    return copy.deepcopy(p36), p38, meta, fit, test
