"""Давление сна (ZEP-134): процесс S Борбели в подсознании — сам решает, когда спать."""

from types import SimpleNamespace

import numpy as np

from heads.subconscious import LOWER, UPPER, Dreamer, Longing, Sleep, wake_window
from runs import live
from runs.live import doze
from runs.live.report import vitals
from tests.runs.test_life import with_heads
from tests.runs.test_live import _View


def _hours_to_sleep(months, load):
    s, h = Sleep(), 0.0
    while not s.sleepy():
        s.step(0.01, load, months)
        h += 0.01
    return h


def test_new_day_tires_faster_than_dull_day():
    """Given день сплошь нового и скучный день, When бодрствует, Then от нового давление растёт быстрее."""
    novel, dull = Sleep(), Sleep()
    for _ in range(50):
        novel.step(0.02, 1.0, 2)
        dull.step(0.02, 0.0, 2)
    assert novel.level > dull.level > LOWER
    assert _hours_to_sleep(2, 1.0) < _hours_to_sleep(2, 0.0)


def test_younger_gets_sleepy_sooner():
    """Given тот же день, When младенцу 1 мес и 12 мес, Then младший засыпает раньше (окно бодрствования по возрасту)."""
    assert wake_window(1) < wake_window(12)
    assert _hours_to_sleep(1, 0.5) < _hours_to_sleep(12, 0.5)
    assert abs(_hours_to_sleep(6, 0.0) - wake_window(6)) < 0.02  # без нагрузки — ровно окно возраста


def test_crying_baby_does_not_fall_asleep():
    """Given давление у порога, When плачет по маме, Then не засыпает; поспал — давление у нижнего порога."""
    s = Sleep(UPPER)
    assert s.sleepy() and not s.sleepy(calling=True)
    s.nap()
    assert s.level == LOWER and s.naps == 1 and not s.sleepy()


def test_load_comes_from_real_signals():
    """Нагрузка — из пульса и слов: скука не грузит, новое и удивление грузят."""
    assert doze.load({"boredom": 1.0, "surprise": 1.0}, False) == 0.0
    assert doze.load({"boredom": 0.0, "surprise": 2.0}, True) == 1.0
    assert doze.load(None, True) == 1.0


def test_falls_asleep_mid_talk_dreams_and_wakes(tmp_path, monkeypatch):
    """Given давление у порога посреди разговора, When такт, Then уснул, сны в окне, проснулся, давление сброшено."""
    life = with_heads(tmp_path)
    rng = np.random.default_rng(0)
    dreamer = Dreamer(axes=4)
    for _ in range(12):
        dreamer.see(rng.integers(0, 255, (2, 8, 8, 3), dtype=np.uint8))
    life.grow("subconscious/dreamer", lambda: dreamer)
    life.grow("subconscious/sleep", lambda: Sleep(UPPER - 1e-3))
    dreams = []
    view = _View()
    view.dream = dreams.append
    ep = SimpleNamespace(i=0, caption=lambda: "мяч", t1=600.0)
    source = SimpleNamespace(show=lambda *a: None, vec=lambda e: np.zeros(3))
    mind = live.Mind(source, [ep], None, view, longing=Longing(), life=life, day=600.0)
    monkeypatch.setattr(doze, "DREAM_SHOW", 0.0)
    monkeypatch.setattr(live.schedule, "at", lambda eps, t: ep)
    monkeypatch.setattr(live, "probs", lambda head, x: np.full(22, 1 / 22))
    mind.tick(5.0)
    sleep = life.get("subconscious/sleep")
    assert "😴 уснул" in view.log["said"] and "🌅 проснулся" in view.log["said"]
    assert len(dreams) == doze.DREAMS and dreams[0].shape == (2, 8, 8, 3)
    assert sleep.level == LOWER and sleep.naps == 1 and not sleep.asleep
    assert "**Давление сна:** 0.30" in vitals(life)
