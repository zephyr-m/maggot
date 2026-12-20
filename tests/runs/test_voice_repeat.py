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
    n = len(poses)
    assert voice.PARTS[0] <= n <= voice.PARTS[1] and poses.shape[1] == len(voice.FREE)
    assert len(audio) > voice.SR * voice.SYLLABLE * n * 0.9
    heard = voice.ear(audio, voice.SR, n)
    assert heard.shape == (n, voice.BANDS) and np.abs(heard).sum() > 0  # частей — сколько поз
    assert np.allclose(heard.mean(1), 0.0)  # форма спектра без громкости
    assert not np.abs(voice.ear(np.zeros(voice.SR), voice.SR)).any()  # тишина — нули
    assert np.allclose(voice.hear(poses), heard)  # детерминизм тракта


def test_mother_word_heard_by_same_ear():
    a, b = voice.mother("мяч"), voice.mother("мяч")
    assert voice.PARTS[0] <= len(a) <= voice.PARTS[1] and a.shape[1] == voice.BANDS and np.allclose(a, b)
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


def test_long_word_heard_in_more_parts():
    """ZEP-130: ухо делит слово по слогам — «машина» на больше частей, чем «кот»."""
    assert len(voice.mother("машина")) > len(voice.mother("кот")) >= voice.PARTS[0]


def test_distance_and_recall_across_lengths():
    """Слогов разное число: расстояние растягивает по времени, память лепета — общая на все места."""
    from heads.consciousness import Voice, distance  # noqa: PLC0415

    a = np.arange(6.0).reshape(3, 2)
    assert distance(a, a) == 0.0 and np.isclose(
        distance(a, np.repeat(a, 2, 0)), distance(np.repeat(a, 2, 0), a)
    )
    skill = Voice()
    skill.babbled(np.array([[0.0], [1.0], [2.0]]), np.array([[0.0], [10.0], [20.0]]))
    skill.babbled(np.array([[3.0]] * 4), np.array([[30.0]] * 4))
    assert np.array_equal(
        skill.recall(np.array([[29.0], [1.0], [19.0], [9.0], [0.0]]))[:, 0], [3, 0, 2, 1, 0]
    )
