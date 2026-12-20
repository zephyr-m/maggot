"""2.8 повтор криво-косо (ZEP-102): лепет своим трактом, повтор слов мамы, награды нет."""

from pathlib import Path

import numpy as np

from milestones import thresholds as T
from milestones.stage2 import m2_8_voice as m28
from runs.experiments import voice as exp
from worlds.room3d import voice


def test_tract_speaks_and_ear_hears():
    rng = np.random.default_rng(0)
    poses = voice.babble(rng)
    audio = voice.say(poses)
    assert poses.shape == (voice.POSES, len(voice.FREE)) and len(audio) > voice.SR * voice.SAY * 0.9
    heard = voice.ear(audio, voice.SR)
    assert heard.shape == (voice.POSES, voice.BANDS) and np.abs(heard).sum() > 0
    assert np.allclose(heard.mean(1), 0.0)  # форма спектра без громкости
    assert not np.abs(voice.ear(np.zeros(voice.SR), voice.SR)).any()  # тишина — нули
    assert np.allclose(voice.hear(poses), heard)  # детерминизм тракта


def test_mother_word_heard_by_same_ear():
    a, b = voice.mother("мяч"), voice.mother("мяч")
    assert a.shape == (voice.POSES, voice.BANDS) and np.allclose(a, b)
    assert (voice.CACHE / "мяч.wav").exists()


def test_session_small(monkeypatch):
    monkeypatch.setattr(T, "VOICE_BABBLE", 6)
    monkeypatch.setattr(T, "VOICE_TRIES", 1)
    monkeypatch.setattr(exp, "WORDS", ("мяч", "кот", "утка"))
    own, babble, first, cross = exp.session(5)
    assert len(own) == 3 and np.shape(babble) == (3, 6) and np.shape(cross) == (3, 3)
    assert all(o <= f + 1e-12 for o, f in zip(own, first, strict=True))  # слышит себя: не хуже первой
    res = m28.check(own, babble, first, cross)
    assert set(res.metrics) == {"closer_share", "babble_gain"}


def test_check_metrics():
    res = m28.check([1.0, 1.0], [[2.0, 2.0, 0.5], [2.0, 2.0, 2.0]], [1.5, 1.0], [[1.0, 3.0], [3.0, 1.0]])
    assert res.metrics["closer_share"] == 1.0
    assert np.isclose(res.metrics["babble_gain"], 1 - 1.0 / (10.5 / 6))
    assert res.details["words"]["identified"] == 1.0


def test_no_reward_in_voice_experiment():
    """Награды нет: судья — своё ухо."""
    text = Path(exp.__file__).read_text(encoding="utf-8").lower()
    assert "reward" not in text
    assert "награда" not in text.replace("награды нет", "")
