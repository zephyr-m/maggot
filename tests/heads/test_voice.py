"""Голос подсознания (ZEP-90): громко во сне, тихо наяву."""

import json
from pathlib import Path

import numpy as np
from week36 import grown

from heads.bud import bud
from heads.consciousness import INSIGHT, Consciousness, voice
from heads.nest import Nest
from milestones.thresholds import VOICE_AWAKE_MAX

ROOT = Path(__file__).resolve().parents[2]


def test_same_signal_louder_asleep():
    """Тот же сигнал подсознания при том же мире во сне весит больше, чем наяву."""
    hint, pot = np.array([0.2, 0.5, 0.9]), np.array([0.5, 1.0, 2.0])
    assert np.all(voice(hint, pot, asleep=True) > voice(hint, pot, asleep=False))
    assert np.all(voice(hint, pot, asleep=False) < VOICE_AWAKE_MAX)


def test_awake_insight_only_when_world_is_quiet():
    """Наяву подсознание берёт фокус («озарение»), только если мир почти молчит; допуск мира важнее."""
    parent, _, meta, _, _ = grown()
    con = bud(Nest(parent, meta), parent).places["consciousness"]
    assert isinstance(con, Consciousness)
    x = np.zeros(len(con.bud.mu))
    base = {"felt": {"consciousness": False}, "region": "утроба", "hint": 0.9}
    assert con.lead(x, {**base, "admit": True, "potential": 1e-6})["focus"][0] == "утроба"
    assert con.lead(x, {**base, "admit": False, "potential": 1.0})["focus"] is None
    assert con.lead(x, {**base, "admit": False, "potential": 1e-6})["focus"][0] == INSIGHT


def test_night_writes_voice_of_the_day():
    """Ночью подсознание пишет голос дня: наяву тихо, во сне громче; без дня — ничего."""
    parent, _, meta, _, _ = grown()
    sub = bud(Nest(parent, meta), parent).places["subconscious"]
    sub.sleep()
    assert sub.voice == []
    for h, p in [(0.6, 1.0), (0.4, 0.8)]:
        sub.hear(h, p)
    sub.sleep()
    assert sub.voice[-1]["awake"] < VOICE_AWAKE_MAX < sub.voice[-1]["asleep"]
    assert sub.heard == []


def test_ultrasound_voice_loud_at_night_quiet_by_day():
    """УЗИ «три головы» (results/): на всех сидах и ночах наяву ниже порога, во сне громче."""
    three = json.loads((ROOT / "results" / "ultrasound.json").read_text())["heads"]
    awake, asleep = (np.array(three[k])[:, 1:] for k in ("voice_awake", "voice_asleep"))
    assert np.all(awake < VOICE_AWAKE_MAX)
    assert np.all(asleep > awake)
