"""Рабочая память и такт первой головы (ZEP-27): слоты ситуации, фокуса и цели."""

import copy
import functools

import numpy as np

from milestones.thresholds import HELDOUT_SEEDS
from trunk.gestation import born
from trunk.mind import SLOTS, Cycle, Workspace
from trunk.seeking import Seeking
from trunk.trunk import CONTEXT
from worlds import scenes, womb

SEED = HELDOUT_SEEDS[0]


@functools.cache
def _born():
    t = born(SEED)
    return t, t.tau(womb.womb_clips(SEED + 100)[:60])


def trained():
    t, tau = _born()
    return copy.deepcopy(t), tau


def test_slot_holds_until_stronger_or_faded():
    """Слабый кусок не вытесняет свежий; угасший — вытесняет. Пустой слот берёт любой."""
    ws = Workspace(decay=0.5)
    assert ws.offer("focus", "a", 0.0, "x")
    assert ws.offer("focus", "b", 1.0, "x")
    ws.tick()
    assert not ws.offer("focus", "c", 0.4, "x")  # держится 1.0·0.5 = 0.5
    assert ws.broadcast()["focus"].content == "b"
    ws.tick()
    assert ws.offer("focus", "c", 0.4, "x")  # угасло до 0.25
    seen = ws.broadcast()
    assert set(seen) == set(SLOTS)
    assert seen["focus"].content == "c" and seen["focus"].age == 0 and seen["goal"] is None
    ws.clear()
    assert all(c is None for c in ws.broadcast().values())


def test_tick_perceives_evaluates_writes_without_changing_trunk():
    """Такт на отложенной утробе: ситуация = r_t ствола, оценка только с полным контекстом,
    действия в такте нет. Под frozen() ствол после жизни тот же."""
    t, tau = trained()
    clip = womb.womb_clips(SEED + 200)[0]
    with t.frozen():
        cyc = Cycle(t, Seeking(tau))
        out = cyc.live(clip, region="womb")
        r_last = t.rs[-1].copy()
    assert len(out) == len(clip)
    assert all(v is None for _, v in out[:CONTEXT])
    assert all(v is not None for _, v in out[CONTEXT:])
    seen, value = out[-1]
    assert set(seen) == set(SLOTS)
    assert np.allclose(seen["situation"].content["r"], r_last)
    assert seen["situation"].content["surprise"] == value["surprise"]
    assert seen["focus"].content == "womb"
    assert not hasattr(cyc, "act")  # выбор действия только после рождения (§5)
    assert len(t.fast.K) == 0  # быстрая память при рождении пуста и не тронута


def test_focus_jumps_to_impossible_event():
    """Привычная сцена → невозможное исчезновение: фокус уходит на новое событие."""
    t, tau = trained()
    rng = np.random.default_rng(5)
    cyc = Cycle(t, Seeking(tau))
    clip = scenes.habituation_clip(rng, n_frames=16)
    for _ in range(6):
        out = cyc.live(clip, region="same")  # быстрая память гасит повтор
    assert out[-1][0]["focus"].content == "same"
    _possible, impossible, ev = scenes.voe_pair("vanish", rng)
    t.learning = False
    out = cyc.live(impossible, region="vanish")
    assert any(seen["focus"].content == "vanish" for seen, _ in out[ev:])


class ScriptTrunk:
    """Ствол-сценарий: «кадр» — это готовая ошибка ожидания. Проверяет только проводку такта."""

    def __init__(self):
        self.rs = []

    def reset(self):
        self.rs = []

    def step(self, frame, body=None):
        self.rs.append(np.zeros(1))
        return float(frame)


def test_goal_is_learning_not_noise_and_fades():
    """Цель — регион, где ошибка падает, а не шумный телевизор. Пока регион не выучен,
    цель держится; когда в нём учить нечего, цель угасает и слот пустеет."""
    rng = np.random.default_rng(0)
    cyc = Cycle(ScriptTrunk(), Seeking(tau=1.0))
    for k in range(4):
        cyc.live(3.0 * np.exp(-(np.arange(16) + 16 * k) / 40), region="learn")
        cyc.live(3.0 + 0.3 * rng.normal(size=16), region="tv")
        goal = cyc.workspace.broadcast()["goal"]
        assert goal is not None and goal.content == "learn" and goal.source == "seeking"
    for _ in range(4):
        out = cyc.live(np.full(16, 0.01), region="learn")  # выучено: прогресса больше нет
    assert cyc.seeking.lp["learn"] == 0
    assert out[-1][0]["goal"] is None
