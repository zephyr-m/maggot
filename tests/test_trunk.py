"""Ствол (задача 1.C, ZEP-8) на вехах стадии 1.

Быстрые тесты: элемент различения, протокол, вехи 1.1 и 1.3 на одном отложенном сиде.
Медленные: полный вердикт по 3 отложенным сидам. Веха 1.2 пока не пройдена
(AUC ≈ 0,69 при пороге 0,85) — это записанный результат, а не пропуск: xfail(strict)
упадёт, когда ствол начнёт её проходить, и тогда отметку надо снять.
"""
import copy

import numpy as np
import pytest

from milestones import m1_1_habituation as m11, m1_2_bateson as m12, m1_3_violation as m13, suite
from milestones.thresholds import HELDOUT_SEEDS
from trunk import DiffElement, Trunk, womb

SEED = HELDOUT_SEEDS[0]
_CACHE = {}


def trained(seed):
    """Ствол, проживший утробу своего сида (кешируется; наружу — копия)."""
    if seed not in _CACHE:
        _CACHE[seed] = Trunk(seed).fit(womb.womb_clips(seed))
    return copy.deepcopy(_CACHE[seed])


def test_element_outputs_difference_and_learns():
    rng = np.random.default_rng(0)
    basis = rng.normal(size=(256, 4))
    X = 0.1 * rng.normal(size=(2000, 4)) @ basis.T
    el = DiffElement(256, 4, rng, eta=0.2)
    r, e = el.infer(X)
    assert np.allclose(e, X - r @ el.W.T)            # наверх уходит разница, не значение
    before = np.mean(e ** 2)
    for _ in range(200):
        r, e = el.infer(X)
        el.learn(e, r)
    assert np.mean(el.infer(X)[1] ** 2) < 0.05 * before


def test_protocol():
    t = trained(SEED)
    clip = womb.drift_clips(np.random.default_rng(0), 1)[0]
    t.reset()
    errs = [t.step(f) for f in clip]
    assert len(errs) == len(clip) and all(np.isfinite(errs))
    assert t.embed(clip).shape == (len(clip) * t.space.W.shape[1],)


def test_trunk_predicts_better_than_copylast():
    t = trained(SEED)
    t.learning = False
    clips = womb.womb_clips(SEED + 500, n_env=20, n_events=40, n_drift=20)
    ours, last = [], []
    for c in clips:
        t.reset()
        ours += [t.step(f) for f in c][2:]
        last += [np.mean((c[i] - c[i - 1]) ** 2) for i in range(2, len(c))]
    assert np.mean(ours) < 0.9 * np.mean(last)


def test_1_1_trunk_passes():
    assert m11.check(trained, SEED).passed


def test_1_3_trunk_passes_untrained_fails():
    r = m13.check(trained, SEED, per_kind=10)
    assert r.passed, r
    assert not m13.check(lambda s: Trunk(s), SEED, per_kind=10).passed  # случайный ствол


@pytest.mark.slow
@pytest.mark.parametrize("check,kw", [
    (m11.check, dict(make_model=trained)),
    (m13.check, dict(make_model=trained)),
])
def test_trunk_passes_on_heldout_seeds(check, kw):
    r = suite.run(check, **kw)
    assert r.passed, (str(r), r.details["per_criterion"])


@pytest.mark.slow
@pytest.mark.xfail(strict=True, reason="1.2: AUC ствола ≈ 0,69 < 0,85; запасы над пикселями и АЭ пройдены (ZEP-11)")
def test_1_2_trunk_on_heldout_seeds():
    r = suite.run(m12.check, make_encoder=trained)
    assert r.passed, (str(r), r.details["per_criterion"])
