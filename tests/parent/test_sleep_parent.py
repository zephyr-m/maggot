"""Сон родительской метакогниции (1.F, ZEP-15) на вехах сна С1–С4 (ZEP-16)."""

import copy

import numpy as np
import pytest

from milestones.stage1 import m1_3_violation as m13
from milestones.stage1 import sleep
from milestones.thresholds import HELDOUT_SEEDS
from parent.sleep import make_sleeper
from worlds.prenatal import womb

SEED = HELDOUT_SEEDS[0]


def test_sleep_one_seed_passes():
    res = sleep.run_one_seed(make_sleeper, SEED)
    assert all(r.passed for r in res.values()), {k: str(v) for k, v in res.items()}


def test_no_sleep_no_gain():
    m = make_sleeper(SEED)
    m.train_day()
    h0, p0 = m.accuracy("heldout"), m.pressure()
    m.sleep(0.0)
    assert m.accuracy("heldout") == h0 and m.pressure() == p0 > 0


def test_sleep_keeps_womb_skills():
    """Повтор вперемешку со сновидениями: после сна в новом мире 1.3 всё ещё проходит."""
    m = make_sleeper(SEED)
    m.train_day()
    m.sleep(1.0)
    m.t.fast.clear()
    assert m13.check(lambda s: copy.deepcopy(m.t), SEED, per_kind=10).passed


@pytest.mark.slow
def test_sleep_suite_on_heldout_seeds():
    res = sleep.run_suite(make_sleeper)
    assert all(r.passed for r in res.values()), {
        k: (str(v), v.details["per_criterion"]) for k, v in res.items()
    }


def test_dreams_reduce_forgetting():
    """Сновидения (generative replay) берегут утробу: после сна в новом мире удивление
    на невозможном (1.3) выше, чем при сне без повтора старого."""

    def slept(dreams):
        m = make_sleeper(SEED)
        if not dreams:
            k = len(m.t.z_mean)
            m.t.dream = lambda *a, **kw: (np.zeros((0, k)), np.zeros((0, len(m.t.r_mean) + womb.N_SENSE)))
        m.train_day()
        m.sleep(1.0)
        m.t.fast.clear()
        return m13.check(lambda s: copy.deepcopy(m.t), SEED, per_kind=10).metrics["surprise_ratio"]

    assert slept(True) > slept(False) + 0.2
