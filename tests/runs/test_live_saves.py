"""Живой режим после первой сессии Zephyr (ZEP-125): ничего не теряется, слова не «взрываются», голос растёт."""

import itertools

import numpy as np
import pytest

from heads.binding import Words
from heads.consciousness import Voice
from runs import live
from runs.live import life as L
from runs.live import report
from tests.runs.test_life import old_heads, with_heads
from tests.runs.test_live import _Mic, _Screen, _speech, _View, _Whisper
from worlds.postnatal.mother import schedule

SEE = staticmethod(lambda fr: fr.reshape(len(fr), -1))


class _CutMic(_Mic):
    """Микрофон, который обрывается посреди сессии (закрыли окно, Ctrl+C)."""

    def __iter__(self):
        yield from itertools.islice(super().__iter__(), 400)  # 40 с из 3 мин
        raise KeyboardInterrupt


def test_interrupted_session_keeps_words_and_day(tmp_path):
    """Given сессию оборвали на 40-й секунде, When жизнь открывают снова, Then выученные слова на месте
    и день записан в журнал с прожитыми минутами (ночь была)."""
    eps = schedule.make(1001, 3.0)
    with pytest.raises(KeyboardInterrupt):
        live.talk(
            tmp_path / "s001",
            1001,
            3.0,
            _CutMic(eps),
            _Screen(),
            _Whisper(eps),
            _View(),
            SEE,
            _speech,
            life=with_heads(tmp_path),
        )
    life = L.Life.open(tmp_path, 1001)
    assert life.get("consciousness/words").vocab
    (day,) = life.days
    assert day["session"] == "s001" and 0.5 < day["minutes"] < 1.0 and "night" in day


def test_scene_keeps_word_binding_finite():
    """Given признаки зрения в тысячи (новые кадры для SFA), When связка учит слова на сцене жизни,
    Then числа конечны и слово узнаётся к своей сцене."""
    rng = np.random.default_rng(0)
    scene = L.Scene(rng.normal(size=(200, 8)))
    a, b = scene(5000 + 300 * rng.normal(size=8)), scene(-4000 + 300 * rng.normal(size=8))
    head = Words(8, 0)
    for _ in range(20):
        head.learn(["чашка"], a)
        head.learn(["часы"], b)
    assert np.isfinite(head.W).all()
    assert report.known(head)["чашка"] > 0.5 and report.known(head)["часы"] > 0.5


def test_repeat_starts_from_last_try_of_the_word():
    """Given прошлый повтор слова звучал ближе, чем память лепета, When повтор снова, Then с него и начинает."""
    skill = Voice()
    skill.babbled(np.zeros((3, 2)), np.ones((3, 4)))
    target = np.zeros((3, 4))
    near = np.full((3, 2), 7.0)
    hear = lambda poses: np.zeros((3, 4)) if poses[0, 0] == 7.0 else np.ones((3, 4))  # noqa: E731
    poses, _, first = skill.repeat(target, hear, lambda p, rng, s: p + 1.0, np.random.default_rng(0), 1, near)
    assert first == 0.0 and np.array_equal(poses, near)


def test_report_shows_what_he_learned(tmp_path, capsys):
    """Given жизнь со словами, When python -m runs.live.report, Then видно день и слова с узнаванием."""
    head = Words(4, 0)
    for _ in range(10):
        head.learn(["мяч"], np.array([1.0, 0, 0, 0]))
        head.learn(["кот"], np.array([0, 1.0, 0, 0]))
    life = with_heads(tmp_path, {"consciousness/words": head})
    life.lived("s001", 12.0)
    life.save()
    assert report.main([str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "Слов узнаёт: 2" in out and "мяч" in out and "день 1: s001" in out
    assert report.main([str(tmp_path / "нет")]) == 1


def test_old_life_relearns_vision_and_words(tmp_path):
    """Given жизнь до ZEP-125 (шаг переноса 0: зрение 2D, слова «взорвались»), When открывают, Then
    зрение и слова убраны (вырастут заново), остальное на месте."""
    path = tmp_path / "life" / "life.npz"
    path.parent.mkdir()
    parts = {"consciousness/words": Words(4, 0), "consciousness/vision": "2D", "subconscious/longing": 0.5}
    L.write(path, {"version": 0, "seed": 1001, "parts": old_heads() | parts, "days": [{"day": 1}]})
    back = L.Life.open(tmp_path, 1001)
    assert back.parts["consciousness"].skills == {} and back.get("subconscious/longing") == 0.5
    assert back.days == [{"day": 1}]
