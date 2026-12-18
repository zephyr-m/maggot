"""Родительская метакогниция (задача 1.C, ZEP-8) и первая голова (1.E, ZEP-13) на вехах стадии 1.

Быстрые тесты: элемент различения, поток «где», протокол, вехи 1.1–1.4 на одном отложенном сиде.
Медленные: полный вердикт вех 1.1–1.4 по 3 отложенным сидам.
"""

import numpy as np
import pytest
from newborn import newborn

from milestones import (
    seeds,
)
from milestones.metrics import auc
from milestones.stage1 import m1_1_habituation as m11
from milestones.stage1 import m1_2_bateson as m12
from milestones.stage1 import m1_3_violation as m13
from milestones.stage1 import m1_4_calibration as m14
from milestones.thresholds import HELDOUT_SEEDS
from parent import DiffElement, Parent, seeking
from parent.gestation import heldout_womb
from parent.head import ConfidenceHead, calibration_inputs, collect
from parent.where import where_code
from worlds import render16
from worlds.prenatal import womb

SEED = HELDOUT_SEEDS[0]


def trained(seed):
    """Родительская метакогниция, прожившая утробу своего сида (один на прогон; наружу — копия)."""
    return newborn(seed)


def test_element_outputs_difference_and_learns():
    rng = np.random.default_rng(0)
    basis = rng.normal(size=(256, 4))
    X = 0.1 * rng.normal(size=(2000, 4)) @ basis.T
    el = DiffElement(256, 4, rng, eta=0.2)
    r, e = el.infer(X)
    assert np.allclose(e, X - r @ el.W.T)  # наверх уходит разница, не значение
    before = np.mean(e**2)
    for _ in range(200):
        r, e = el.infer(X)
        el.learn(e, r)
    assert np.mean(el.infer(X)[1] ** 2) < 0.05 * before


def test_where_code_ignores_look():
    """Одно положение, разная внешность → код почти тот же; другое положение → далеко."""

    def frame(x, inten, rad):
        return render16.finish(render16.splat(render16.blank(), x, 0.5, rad, inten), 0.0)

    a, b, c = frame(0.3, 1.0, 0.09), frame(0.3, 0.45, 0.03), frame(0.6, 1.0, 0.09)
    assert np.linalg.norm(where_code(a) - where_code(b)) < 0.3 * np.linalg.norm(where_code(a) - where_code(c))


def test_protocol():
    t = trained(SEED)
    clip = womb.drift_clips(np.random.default_rng(0), 1)[0]
    t.reset()
    errs = [t.step(f) for f in clip]
    assert len(errs) == len(clip) and all(np.isfinite(errs))
    assert t.embed(clip).shape == (len(clip) * t.space.W.shape[1],)


def test_parent_predicts_better_than_copylast():
    t = trained(SEED)
    clips = womb.womb_clips(SEED + 500, n_env=20, n_events=40, n_drift=20, n_waves=20)
    ours, last = [], []
    for c in clips:
        ours += list(t.errors(c)[2:])
        last += [np.mean((c[i] - c[i - 1]) ** 2) for i in range(2, len(c))]
    assert np.mean(ours) < 0.9 * np.mean(last)


def test_1_1_parent_passes():
    assert m11.check(trained, SEED).passed


def test_1_3_parent_passes_untrained_fails():
    r = m13.check(trained, SEED, per_kind=10)
    assert r.passed, r
    assert not m13.check(Parent, SEED, per_kind=10).passed  # случайная родительская метакогниция


def test_1_2_parent_passes_what_stream_fails():
    assert m12.check(trained, SEED, n_pairs=80).passed

    class What:  # поток «что»: по внешности
        def __init__(self, s):
            self.t = trained(s)

        def embed(self, clip):
            return self.t.embed(clip, stream="what")

    assert not m12.check(What, SEED, n_pairs=80).passed


def calibration(seed, small=False):
    t = trained(seed)
    if small:
        kw = {"n_env": 40, "n_events": 80, "n_drift": 40, "n_waves": 40}
        fit_clips, test_clips = womb.womb_clips(seed + 100, **kw), womb.womb_clips(seed + 200, **kw)
    else:
        fit_clips, test_clips = heldout_womb(seed)
    head = ConfidenceHead().fit(t, fit_clips)
    p, logits, err = calibration_inputs(t, head, test_clips)
    return m14.check(p, logits, err, seed, tau=head.tau), p, logits, err < head.tau


def test_1_4_head_calibrated_and_sharp():
    r, p, logits, good = calibration(SEED, small=True)
    assert r.passed, r
    # ECE не видит остроты: константа 0,5 тоже калибрована. Голова должна различать сцены
    # лучше сырого сигнала «ошибка как в прошлый раз».
    assert auc(p, good) > max(0.9, auc(logits, good))


@pytest.mark.slow
def test_1_4_on_heldout_seeds():
    r = seeds.run(lambda seed: calibration(seed)[0])
    assert r.passed, (str(r), r.details["per_criterion"])


@pytest.mark.slow
@pytest.mark.parametrize(
    "check,kw",
    [
        (m11.check, {"make_model": trained}),
        (m12.check, {"make_encoder": trained}),
        (m13.check, {"make_model": trained}),
    ],
)
def test_parent_passes_on_heldout_seeds(check, kw):
    r = seeds.run(check, **kw)
    assert r.passed, (str(r), r.details["per_criterion"])


def test_frozen_is_the_only_way_to_look():
    """ZEP-35: frozen() не меняет ни медленные веса, ни быструю память, возвращает learning;
    slow=True смотрит без быстрой памяти; τ — одна и та же у головы и родительской метакогниции."""
    t = Parent(3)
    t.fit(womb.womb_clips(3, n_env=10, n_events=20, n_drift=10, n_waves=10), space_epochs=2, time_epochs=2)
    clip = womb.womb_clips(4, n_env=0, n_events=1, n_drift=0, n_waves=0)[0]
    for f in clip:  # день: учится только быстрая память
        t.step(f)
    t.reset()
    before = [a.copy() for a in (t.space.W, t.where.W, *t.time.p.values(), t.fast.K, t.fast.V)]
    t.learning = True
    fast_err = t.errors(clip)
    slow_err = t.errors(clip, slow=True)
    after = (t.space.W, t.where.W, *t.time.p.values(), t.fast.K, t.fast.V)
    assert all(np.array_equal(a, b) for a, b in zip(before, after, strict=True))
    assert t.learning and not t.rs
    assert fast_err[2:].mean() < slow_err[2:].mean()  # быстрая память помнит клип
    clips = womb.womb_clips(5, n_env=4, n_events=4, n_drift=4, n_waves=4)
    head = ConfidenceHead().fit(t, clips)
    assert head.tau == float(np.median(collect(t, clips)[1])) == t.tau(clips)


def test_head_sees_value_and_is_not_worse():
    """ZEP-36: родительская метакогниция при рождении несёт SEEKING, голова видит ценность в признаках
    и различает кадры не хуже головы без неё (AUC на отложенной утробе)."""
    t = trained(SEED)
    assert t.seeking is not None
    kw = {"n_env": 40, "n_events": 80, "n_drift": 40, "n_waves": 40}
    fit_clips, test_clips = womb.womb_clips(SEED + 100, **kw), womb.womb_clips(SEED + 200, **kw)
    aucs = {}
    for value in (True, False):
        head = ConfidenceHead(value=value).fit(t, fit_clips)
        p, _, err = calibration_inputs(t, head, test_clips)
        aucs[value] = auc(p, err < head.tau)
    assert aucs[True] >= aucs[False] - 0.005, aucs
    sig = seeking.look(t, test_clips[:20])
    assert set(sig) == set(seeking.SIGNALS) and 0 < sig["drive"] <= 1
