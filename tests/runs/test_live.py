"""Живой разговор с окном (ZEP-92): что видит, что услышал, какое слово ждёт, как растёт связь."""

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from runs import live
from tests.runs.test_life import with_heads
from worlds.postnatal.mother import record, schedule, transcribe
from worlds.room3d import voice as tract


class _View:
    """Фальшивое окно Rerun: запоминает, что показано."""

    def __init__(self):
        self.log = {"scene": 0, "heard": [], "expects": 0, "bond": []}

    def at(self, t):
        self.t = t

    def scene(self, frame):
        assert frame.shape == (64, 64)  # глаза сознания (ZEP-96)
        self.log["scene"] += 1

    def heard(self, text):
        self.log["heard"].append(text)

    def expects(self, probs):
        assert np.isclose(probs.sum(), 1) and len(probs) == 22
        self.log["expects"] += 1

    def bond(self, word, p):
        self.log["bond"].append((word, p))

    def said(self, text):
        self.log.setdefault("said", []).append(text)

    def longing(self, level):
        self.log.setdefault("longing", []).append(level)

    def vitals(self, text):
        self.log.setdefault("vitals", []).append(text)

    def now(self, caption, muted):
        self.log.setdefault("now", []).append((caption, muted))

    def level(self, rms, bands):
        assert len(bands) == live.BANDS
        self.log.setdefault("level", []).append(rms)


class _Mic:
    """Мама говорит в каждом эпизоде: тон 1 с в начале эпизода, дальше тишина."""

    def __init__(self, eps):
        self.eps = eps

    def __iter__(self):
        n = 0
        while True:
            t = n * record.BLOCK / record.RATE
            ep = schedule.at(self.eps, t)
            loud = ep is not None and t - ep.t0 < 1.0
            yield (loud * 1000 * np.sin(np.arange(record.BLOCK) / 5)).astype(np.int16)
            n += 1


def _speech(audio, rate):
    loud = [
        i for i in range(0, len(audio), record.BLOCK) if np.abs(audio[i : i + record.BLOCK]).mean() > 0.01
    ]
    return [(loud[0] / rate, (loud[-1] + record.BLOCK) / rate)] if loud else []


class _Whisper:
    """Фальшивый Whisper: в каждой фразе мама называет первый предмет эпизода."""

    def __init__(self, eps):
        self.eps, self.t = eps, 0.0

    def transcribe(self, audio, **kw):
        names = [e.concepts[0] for e in self.eps if e.t0 <= self.t + len(audio) / record.RATE]
        self.t += len(audio) / record.RATE
        w = SimpleNamespace(word=f" смотри, {names[-1]}", start=0.2, end=0.8, probability=0.9)
        return [SimpleNamespace(words=[w])], None


class _Screen:
    def show(self, *a):
        pass


def test_live_window_shows_and_learns(tmp_path, monkeypatch):
    """Сессия с окном: кадры сцены идут, слова слышны, связь пишется; голова сохраняется и грузится."""
    monkeypatch.setattr(live.world.World, "sync", True)  # микрофон теста быстрее жизни: каждый такт — кадр
    eps = schedule.make(1001, 3.0)
    view = _View()
    see = lambda fr: fr.reshape(len(fr), -1)  # noqa: E731 — пиксели вместо зрения 2.3
    path = live.talk(
        tmp_path / "s001",
        1001,
        3.0,
        _Mic(eps),
        _Screen(),
        _Whisper(eps),
        view,
        see,
        _speech,
        life=with_heads(tmp_path),
    )
    assert path.exists() and (tmp_path / "life" / "life.npz").exists()
    assert view.log["scene"] > 100 and view.log["expects"] >= len(eps)
    assert len(view.log["heard"]) >= len(eps) - 2 and all(" — про " in h for h in view.log["heard"])
    words = [w for w, _ in view.log["bond"]]
    assert set(words) <= {e.concepts[0] for e in eps} and len(words) >= len(eps) - 2
    assert all(0 < v < 1 for _, v in view.log["bond"])  # вероятность верного слова среди 22
    assert transcribe.load(tmp_path / "s001")[0].text.startswith("смотри")
    life = live.Life.open(tmp_path, 1001)
    head = life.get("consciousness/words")
    assert [d["session"] for d in life.days] == ["s001"]
    assert life.days[0]["night"]["replay"] > 0  # после сессии — ночь (ZEP-120)
    assert head.vocab and "смотри" in head.vocab


class _AskedError(Exception):
    """Остановка запуска сразу после выбора модели: до микрофона и окна не доходим."""


def test_each_session_has_own_log(tmp_path, monkeypatch):
    """Журнал сессии — logs/live/<сессия>.log в репозитории, у каждого запуска свой."""
    monkeypatch.setattr(live, "LOGS", tmp_path / "logs" / "live")
    first = live.log_path("data/mother/s004")
    second = live.log_path("data/mother/s005")
    assert first == tmp_path / "logs" / "live" / "s004.log"
    assert second.name == "s005.log"
    assert first.parent.is_dir()


def test_live_takes_small_whisper(tmp_path, monkeypatch):
    """Живой разговор без --model берёт лёгкий small (ZEP-94)."""
    asked = []

    def load_model(size):
        asked.append(size)
        raise _AskedError

    monkeypatch.setattr(transcribe, "load_model", load_model)
    with pytest.raises(_AskedError):
        live.main([str(tmp_path / "s001"), "--seed", "1001"])
    assert asked == ["small"]


def test_mute_silences_and_spectrum_shows_voice(tmp_path):
    """Enter выключает микрофон: дальше тишина и громкость 0; спектр тона виден в своей полосе."""
    tone = (1000 * np.sin(2 * np.pi * 440 * np.arange(record.BLOCK) / record.RATE)).astype(np.int16)
    bands = live.spectrum(tone)
    assert np.argmax(bands) == int(440 // (4000 / live.BANDS))
    mute = live.Mute(keys=iter(["\n"]))  # одно нажатие Enter
    import time  # noqa: PLC0415

    time.sleep(0.05)
    assert mute.on
    eps = schedule.make(1001, 0.5)
    view = _View()
    live.talk(
        tmp_path / "s",
        1001,
        0.5,
        _Mic(eps),
        _Screen(),
        _Whisper(eps),
        view,
        lambda fr: fr.reshape(len(fr), -1),
        _speech,
        mute,
        life=with_heads(tmp_path),
    )
    assert max(view.log["level"]) == 0 and all(m for _, m in view.log["now"])
    assert not view.log["heard"]


def test_live_repeats_heard_word_aloud(tmp_path, monkeypatch):
    """Отвечает голосом (ZEP-113): узнал слово — повторил трактом в колонки; карта копится между сессиями."""
    monkeypatch.setattr(live.speaker, "TRIES", 1)
    played = []
    eps = schedule.make(1001, 1.0)
    view = _View()
    life = with_heads(tmp_path)
    speaker = live.Speaker(life, 1001, view, play=lambda s, r: played.append((len(s), r)), babble=4)
    see = lambda fr: fr.reshape(len(fr), -1)  # noqa: E731 — пиксели вместо зрения 2.3
    live.talk(
        tmp_path / "s001",
        1001,
        1.0,
        _Mic(eps),
        _Screen(),
        _Whisper(eps),
        view,
        see,
        _speech,
        speaker=speaker,
        life=life,
    )
    named = [w for w, _ in view.log["bond"]]
    assert named and len(played) == len(named) and all(r == tract.SR for _, r in played)
    repeats = [t for t in view.log["said"] if "криво-косо" in t]
    assert len(repeats) == len(named) and all(
        any(k in t for k in ("криво-косо", "похвала", "уснул", "проснулся")) for t in view.log["said"]
    )
    again = live.Speaker(live.Life.open(tmp_path, 1001), 1001, view, play=lambda s, r: None, babble=0)
    assert len(again.skill.poses) == 4 + len(named)  # свои повторы — в карту «поза → звук»


def test_own_voice_not_heard_by_whisper():
    """Пока он говорит, микрофон для Whisper молчит; звук мамы помнится для повтора."""
    speaker = SimpleNamespace(speaking=threading.Event(), answered=lambda: None)
    mind = live.Mind(None, [], None, _View(), speaker)
    mind.tick = lambda t: None
    tone = np.full(record.BLOCK, 1000, np.int16)
    tap = live._Tap([tone, tone], mind)
    it = iter(tap)
    assert next(it).any()
    speaker.speaking.set()
    assert not next(it).any()
    assert np.allclose(mind.clip(0.0, record.BLOCK / record.RATE), 1000)


def test_misses_mother_in_silence_and_calls_her(tmp_path):
    """Тоска (ZEP-115): в тишине растёт и в окно; соскучился — зовёт своим голосом; голос мамы успокаивает."""
    from heads.subconscious import Longing  # noqa: PLC0415

    played = []
    view = _View()
    speaker = live.Speaker(with_heads(tmp_path), 1001, view, play=lambda s, r: played.append(r), babble=2)
    mind = live.Mind(None, [], None, view, speaker, longing=Longing(0.69))
    for _ in range(20):
        mind.miss(1.0, voice=False)
    speaker.jobs.join()
    assert view.log["longing"][-1] > 0.69 and played and "😢 зовёт маму" in view.log["said"]
    before = mind.longing.level
    mind.longing.held = True  # обнимает
    mind.miss(5.0, voice=False)
    assert mind.longing.level < before / 2


def test_click_on_maggot_is_a_hug():
    from runs.live.window import BABY, hugged  # noqa: PLC0415

    item = lambda path: SimpleNamespace(type="entity", entity_path=path)  # noqa: E731
    assert hugged([item("/" + BABY)]) and not hugged([item("/комната/предметы/мяч")]) and not hugged([])


def test_mic_button_toggles_and_shows_state(monkeypatch):
    """Кнопка микрофона во вкладке (ZEP-131): нажал — выключен, нажал ещё — слушает; терминал не читается."""
    from runs.live.window import MIC, mic_switch  # noqa: PLC0415

    threads = []
    monkeypatch.setattr(live.threading, "Thread", lambda **kw: threads.append(kw))
    mute = live.Mute()
    assert not threads  # без --native Enter не слушаем: кнопка — единственный выключатель
    assert not mute.on
    assert mic_switch(mute) == MIC[True] and mute.on
    assert mic_switch(mute) == MIC[False] and not mute.on


def test_stop_midway_keeps_session(tmp_path):
    """Выход посреди разговора (ZEP-132): сессия дописана — session.json с записанной длительностью и grounded.json."""
    eps = schedule.make(1001, 3.0)
    stop = threading.Event()
    stop_at = int(60 * record.RATE / record.BLOCK)  # мама уходит через минуту из трёх

    def mic():
        for n, block in enumerate(_Mic(eps)):
            if n == stop_at:
                stop.set()
            yield block

    see = lambda fr: fr.reshape(len(fr), -1)  # noqa: E731 — пиксели вместо зрения 2.3
    blocks = live.until(mic(), stop)
    live.talk(
        tmp_path / "s001",
        1001,
        3.0,
        blocks,
        _Screen(),
        _Whisper(eps),
        _View(),
        see,
        _speech,
        life=with_heads(tmp_path),
    )
    meta, _ = record.load(tmp_path / "s001")
    assert 59 < meta["duration_s"] < 61
    assert (tmp_path / "s001" / "grounded.json").exists()
