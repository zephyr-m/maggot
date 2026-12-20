"""Слой рефлексов (ZEP-30): порядок латентностей и поглощение команды сверху.
Дуга в пути вынашивания (ZEP-44): спинной мозг плода в петле тела утробы."""

from functools import cache

import numpy as np
import pytest

from parent.gestation import womb_of
from spine.reflex import (
    FELT,
    LEFT,
    RIGHT,
    Appraisal,
    Consciousness,
    DelayLine,
    ReflexArc,
    fetal_arc,
    grow_spinal,
    live,
)
from worlds.prenatal import womb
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
    """На толчок извне: t(рефлекс) < t(больно) < t(сознание), рефлекс — на такте толчка."""
    arc = ReflexArc(spinal(seed))
    t0, *_ = _episode(seed, arc, BURN)
    (tr,), (ta,), (td,) = (arc.events[k][:1] for k in ReflexArc.LAYERS)
    assert t0 == tr < ta < td


@pytest.mark.parametrize("seed", SEEDS)
def test_lower_layer_does_not_wait(seed):
    """Рефлекс не ждёт оценки, оценка не ждёт сознания: замедление верхнего слоя
    не сдвигает нижний и не меняет команды в тело."""
    base = ReflexArc(spinal(seed))
    _, _, _, out = _episode(seed, base, BURN)
    slow = ReflexArc(spinal(seed), Appraisal(delay=8), Consciousness(delay=8))
    _, _, _, out_slow = _episode(seed, slow, BURN)
    assert slow.events["reflex"] == base.events["reflex"]
    assert np.array_equal(out, out_slow)
    slow_consciousness = ReflexArc(spinal(seed), consciousness=Consciousness(delay=8))
    _episode(seed, slow_consciousness, BURN)
    assert slow_consciousness.events["appraisal"] == base.events["appraisal"]
    assert slow_consciousness.events["consciousness"][0] > base.events["consciousness"][0]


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
        Consciousness(delay=0)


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


@pytest.mark.parametrize("seed", (1001, 2001))
def test_arc_lives_in_womb_of(seed):
    """Утроба плода (parent.gestation.womb_of): толчок извне → в клипе рефлекс < «больно» < сознание,
    копия команды после толчка — «прочь» (рефлекс подавил лепет), валентность < 0.
    Без толчка дуга молчит, и клип тот же, что в мире без петли тела."""
    kw = {"n_env": 30, "n_events": 0, "n_drift": 0, "n_waves": 0, "body_dropout": 0.0}
    clips, bare = womb_of(seed, **kw), womb.womb_clips(seed, **kw)
    hold = fetal_arc(seed).spinal.hold
    pushed = 0
    for c, b in zip(clips, bare, strict=True):
        first = [np.flatnonzero(c.felt[:, i]) for i in range(3)]
        if not len(first[0]):
            assert not c.felt.any() and np.array_equal(np.asarray(c), np.asarray(b))
            continue
        pushed += 1
        t0, th, td = (f[0] for f in first)
        assert t0 < th < td and c.felt[th, FELT.index("valence")] < 0
        cmd = c.body[t0 + 1 : t0 + 1 + hold, : womb.N_CMD].argmax(1)
        assert len(set(cmd)) == 1 and cmd[0] in (LEFT, RIGHT)
    assert 2 <= pushed <= 15  # доля толчков PUSH_RATE = 0,2 от 30 клипов


def test_without_pushes_womb_is_as_before():
    """Без толчков утроба плода та же, что до подключения дуги: кадры и тело совпадают с миром
    без петли тела (а он — с прежним, толчки решает свой генератор), дуга молчит."""
    kw = {"n_env": 20, "n_events": 4, "n_drift": 2, "n_waves": 2, "push_rate": 0.0}
    for c, b in zip(womb_of(1001, **kw), womb.womb_clips(1001, **kw), strict=True):
        assert np.array_equal(np.asarray(c), np.asarray(b)) and np.array_equal(c.body, b.body)
        assert c.felt is None or not c.felt.any()


def test_grasp_reflex_closes_on_palm_touch_and_holds_then_releases():
    """Хватательный рефлекс (ZEP-101): касание ладони → «сжать» до упора, команда сверху подавлена."""
    from spine.reflex import GRASP_HOLD, Grasp  # noqa: PLC0415

    g = Grasp(close=17.6)
    assert g(False, 0.3) == 0.3 and not g.holding  # без касания — команда сверху
    assert g(True, 0.0) == 17.6 and g.holding
    for _ in range(GRASP_HOLD - 1):
        assert g(False, 0.0) == 17.6  # держит ещё GRASP_HOLD кадров
    assert g(False, 0.0) == 0.0 and not g.holding
