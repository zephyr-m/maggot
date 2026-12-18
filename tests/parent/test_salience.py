"""Потенциал внимания первой головы и выбор игры (ZEP-28): значимость из удивления,
неуверенности головы и SEEKING; игра — латентная причина ситуации."""

import numpy as np
import pytest
from newborn import newborn

from milestones.thresholds import HELDOUT_SEEDS
from parent.gestation import heldout_womb
from parent.head import ConfidenceHead, rollout
from parent.mind.salience import GameChoice, Salience, arbitrate, situation, uncertainty
from parent.parent import CONTEXT
from parent.seeking import Seeking
from worlds import scenes
from worlds.prenatal import waves, womb

SEED = HELDOUT_SEEDS[0]
_CACHE = {}


def trained():
    if not _CACHE:
        _CACHE["tau"] = newborn(SEED).tau(womb.womb_clips(SEED + 100)[:60])
    return newborn(SEED), _CACHE["tau"]


def test_uncertainty_and_arbitration():
    assert uncertainty(0.5) == pytest.approx(1.0)
    assert uncertainty(0.99) < 0.1 and uncertainty(0.01) < 0.1
    assert arbitrate({"метакогниция": 0.3}) == "метакогниция"
    assert arbitrate({"привычка": 0.2, "размышление": 0.7}) == "привычка"
    with pytest.raises(ValueError):
        arbitrate({})


def test_potential_grows_with_surprise_doubt_and_value():
    sal = Salience(tau=1.0)
    base = sal.potential(1.0, p=0.95)
    assert sal.potential(5.0, p=0.95) > base
    assert sal.potential(1.0, p=0.5) > base
    assert sal.potential(1.0, p=0.95, value=1.0) > base
    assert sal.potential(1.0) < base + 1e-9  # нет головы: неуверенность не добавляется


def test_familiar_stops_passing_new_passes():
    """Привычное перестаёт проходить в рабочую память, редкое выделяется."""
    sal = Salience(tau=1.0)
    rng = np.random.default_rng(0)
    flat = [sal.observe(1.0 + 0.05 * rng.normal(), p=0.9)["admit"] for _ in range(60)]
    assert sum(flat[-30:]) <= 3
    assert sal.observe(10.0, p=0.5)["admit"]


def test_new_game_on_new_situation_and_on_conflict():
    gc = GameChoice(lam=1.0)
    a, b = np.zeros(4), np.r_[3.0, 0, 0, 0]
    assert gc.choose(a) == 0
    assert gc.choose(a + 0.1) == 0
    assert gc.choose(b) == 1
    assert gc.choose(b + 0.1) == 1
    assert gc.choose(a, conflict=True) == 2  # авторы спорят: старая игра не объясняет
    assert len(gc) == 3


def test_parent_habituation_then_impossible_event():
    """Родительская метакогниция из утробы: повтор одного клипа гасит допуск в рабочую память, невозможное
    событие после этого снова проходит (как SEEKING, но решает, что заметить)."""
    t, tau = trained()
    rng = np.random.default_rng(5)
    clip = scenes.habituation_clip(rng, n_frames=16)
    sal, sk = Salience(tau), Seeking(tau)
    for _rep in range(6):
        t.reset()
        t.step(clip[0])  # первый кадр без контекста не считается
        admits = []
        for f in clip[1:]:
            e = t.step(f)
            admits.append(sal.observe(e, value=sk.observe(e, "same")["value"])["admit"])
    assert not any(admits)

    _possible, impossible, ev = scenes.voe_pair("vanish", rng)
    t.learning = False
    t.reset()
    t.step(impossible[0])
    out = [sal.observe(t.step(f)) for f in impossible[1:]]
    assert any(o["admit"] for o in out[ev - 1 :])


def test_head_doubt_marks_impossible_event():
    """Первая голова + удивление: пик потенциала на невозможном событии выше, чем на
    возможном, в каждой из 10 пар (отложенные сцены)."""
    t, tau = trained()
    head = ConfidenceHead().fit(t, heldout_womb(SEED)[0][:80])
    sal = Salience(tau)
    wins = []
    for i in range(10):
        possible, impossible, ev = scenes.voe_pair("vanish", np.random.default_rng(300 + i))
        peaks = []
        for clip in (possible, impossible):
            X, E, _ = rollout(t, clip)
            pot = [sal.potential(e, p) for e, p in zip(E, head.prob(X), strict=True)]
            peaks.append(max(pot[ev - CONTEXT :]))
        wins.append(peaks[1] > peaks[0])
    assert all(wins)


def test_games_from_parent_do_not_mix_sources():
    """Игры по ситуации родительской метакогниции: источники утробы (лепет, события, дрейф, волны) не
    смешиваются в одной игре, а игр меньше, чем клипов. Номер игры — регион SEEKING."""
    t, tau = trained()
    rng = np.random.default_rng(7)
    sources = [
        womb.womb_env_clips(rng, 20),
        scenes.voe_possible_clips(rng, 20),
        womb.drift_clips(rng, 20),
        waves.wave_clips(rng, 20),
    ]
    items = [(k, c) for k, clips in enumerate(sources) for c in clips]
    order = np.random.default_rng(0).permutation(len(items))
    gc, sk = GameChoice(), Seeking(tau)
    games, labels = [], []
    for i in order:
        k, clip = items[i]
        g = gc.choose(situation(t, clip))
        games.append(g)
        labels.append(k)
        sk.observe(t.errors(clip)[CONTEXT:].mean(), region=g)
    games, labels = np.array(games), np.array(labels)
    purity = sum(np.bincount(labels[games == g]).max() for g in set(games)) / len(games)
    assert purity > 0.85
    assert len(sources) <= len(gc) <= len(items) // 3
    assert set(sk.visits) == set(games)
