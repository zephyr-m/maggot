"""Слой рефлексов (ZEP-30): порядок латентностей и поглощение команды сверху."""

from functools import cache

import numpy as np
import pytest

from spine.reflex import LEFT, RIGHT, Appraisal, DelayLine, Dialog, ReflexArc, grow_spinal, live
from worlds.prenatal.babbling import Body, babble_actions

SEEDS = range(5)
BURN = 2500.0  # сильный толчок извне: «ожог»


@cache
def spinal(seed):
    return grow_spinal(seed)


def _episode(seed, arc, push=None, n_steps=40):
    """Лепет сида и, если задан, один толчок: (такт толчка, команды лепета, команды в тело)."""
    rng = np.random.default_rng(1000 + seed)
    t0 = int(rng.integers(10, 30))
    side = 1.0 if rng.random() < 0.5 else -1.0
    actions = babble_actions(rng, n_steps)
    pushes = {} if push is None else {t0: (side * push, 0.0)}
    out = live(arc, rng, actions, pushes)
    return t0, side, actions, out


@pytest.mark.parametrize("seed", SEEDS)
def test_latency_order(seed):
    """На толчок извне: t(рефлекс) < t(больно) < t(диалог), рефлекс — на такте толчка."""
    arc = ReflexArc(spinal(seed))
    t0, *_ = _episode(seed, arc, BURN)
    (tr,), (ta,), (td,) = (arc.events[k][:1] for k in ReflexArc.LAYERS)
    assert t0 == tr < ta < td


@pytest.mark.parametrize("seed", SEEDS)
def test_lower_layer_does_not_wait(seed):
    """Рефлекс не ждёт оценки, оценка не ждёт диалога: замедление верхнего слоя
    не сдвигает нижний и не меняет команды в тело."""
    base = ReflexArc(spinal(seed))
    _, _, _, out = _episode(seed, base, BURN)
    slow = ReflexArc(spinal(seed), Appraisal(delay=8), Dialog(delay=8))
    _, _, _, out_slow = _episode(seed, slow, BURN)
    assert slow.events["reflex"] == base.events["reflex"]
    assert np.array_equal(out, out_slow)
    slow_dialog = ReflexArc(spinal(seed), dialog=Dialog(delay=8))
    _episode(seed, slow_dialog, BURN)
    assert slow_dialog.events["appraisal"] == base.events["appraisal"]
    assert slow_dialog.events["dialog"][0] > base.events["dialog"][0]


@pytest.mark.parametrize("seed", SEEDS)
def test_withdrawal_subsumes_command(seed):
    """Рефлекс подавляет команду сверху на hold тактов: прочь от источника, потом лепет."""
    sp = spinal(seed)
    arc = ReflexArc(sp)
    t0, side, actions, out = _episode(seed, arc, BURN)
    away = RIGHT if side > 0 else LEFT
    assert (out[t0 + 1 : t0 + 1 + sp.hold] == away).all()
    assert np.array_equal(out[: t0 + 1], actions[: t0 + 1])  # до стимула тело слушает лепет


@pytest.mark.parametrize("seed", SEEDS)
def test_own_movement_and_touch_are_not_stimuli(seed):
    """Своё движение (отложенный лепет) и лёгкое касание рефлекс не запускают."""
    arc = ReflexArc(spinal(seed))
    for r in range(5):
        rng = np.random.default_rng(5000 + 10 * seed + r)
        live(arc, rng, babble_actions(rng, 100))
        assert arc.events == {k: [] for k in ReflexArc.LAYERS}
    _episode(seed, arc, push=300.0)
    assert arc.events["reflex"] == []


def test_delay_line():
    line = DelayLine(2)
    assert [line(x) for x in (1.0, 2.0, 3.0)] == [0.0, 0.0, 1.0]
    with pytest.raises(AssertionError):
        Appraisal(delay=0)
    with pytest.raises(AssertionError):
        Dialog(delay=0)


def test_appraisal_valence():
    """«Больно» — отрицательная валентность, она гаснет с утечкой."""
    a = Appraisal(delay=1)
    fired = [a(x) for x in (3.0, 0.0, 0.0, 0.0, 0.0)]
    assert fired == [False, True, False, False, False]
    assert -3.0 < a.valence < 0.0


def test_push_moves_body():
    """Толчок извне сдвигает тело в свою сторону, хоть команда «стоять»."""
    shifts = []
    for side in (1.0, -1.0):
        body = Body(np.random.default_rng(0), 10, n_objects=0)
        body.step(0)
        body.push((side * BURN, 0.0))
        shifts.append(body.step(0)[0][0])
        body.close()
    assert shifts[0] > 0 > shifts[1]
