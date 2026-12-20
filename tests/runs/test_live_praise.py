"""Похвала мамы (ZEP-127): её голос сразу после повтора — награда, попытка становится опорой."""

import numpy as np

from heads.consciousness import Voice
from runs import live
from tests.runs.test_life import with_heads
from tests.runs.test_live import _View
from worlds.room3d import voice as tract


def test_praised_try_is_the_start_even_if_ear_disagrees():
    """Given похваленная попытка дальше на слух, When повтор, Then он начинается с неё."""
    skill = Voice()
    skill.babbled(np.zeros((2, 3)), np.zeros((2, 4)))
    target = np.zeros((2, 4))
    praised = np.ones((2, 3))
    hear = lambda poses: np.asarray(poses)[:, :1].repeat(4, 1)  # noqa: E731 — «ухо»: звук = первая поза
    still = lambda poses, rng, step: poses  # noqa: E731 — подстройка ничего не меняет
    rng = np.random.default_rng(0)
    poses, _, first = skill.repeat(target, hear, still, rng, 1, start=None, praised=praised)
    assert np.array_equal(poses, praised) and first == 1.0
    poses, _, first = skill.repeat(target, hear, still, rng, 1)
    assert first == 0.0  # без похвалы судья — своё ухо


def _speaker(tmp_path, now):
    life = with_heads(tmp_path)
    return life, live.Speaker(life, 1001, _View(), play=lambda s, r: None, babble=2, clock=lambda: now[0])


def test_voice_right_after_repeat_is_praise_and_lives_on(tmp_path, monkeypatch):
    """Given повтор «мяч», When мама заговорила через 1 с, Then попытка похвалена и есть в жизни."""
    monkeypatch.setattr(live.speaker, "TRIES", 1)
    now = [0.0]
    life, speaker = _speaker(tmp_path, now)
    audio = tract.say(tract.babble(np.random.default_rng(1)), 0.5)
    speaker.say("мяч", audio, tract.SR)
    speaker.jobs.join()
    now[0] += 1.0
    speaker.answered()
    assert (
        "мяч" in speaker.skill.praised and "😊 похвала дошла: «мяч» — так и буду" in speaker.view.log["said"]
    )
    life.save()
    again = live.Life.open(tmp_path, 1001).get("consciousness/voice")
    assert np.array_equal(again.praised["мяч"], speaker.skill.praised["мяч"])


def test_late_or_instant_voice_is_not_praise(tmp_path, monkeypatch):
    """Given повтор, When мама молчала дольше окна (или звук сразу же — эхо), Then похвалы нет."""
    monkeypatch.setattr(live.speaker, "TRIES", 1)
    now = [0.0]
    _, speaker = _speaker(tmp_path, now)
    audio = tract.say(tract.babble(np.random.default_rng(1)), 0.5)
    speaker.say("мяч", audio, tract.SR)
    speaker.jobs.join()
    speaker.answered()  # эхо колонок в тот же миг
    assert not speaker.skill.praised
    now[0] += live.speaker.PRAISE[1] + 1
    speaker.answered()
    assert not speaker.skill.praised and speaker.last is None
