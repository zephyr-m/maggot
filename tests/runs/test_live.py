"""Живой разговор с окном (ZEP-92): что видит, что услышал, какое слово ждёт, как растёт связь."""

from types import SimpleNamespace

import numpy as np
import pytest

from runs import live
from worlds.postnatal.mother import record, schedule, transcribe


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


def test_live_window_shows_and_learns(tmp_path):
    """Сессия с окном: кадры сцены идут, слова слышны, связь пишется; голова сохраняется и грузится."""
    eps = schedule.make(1001, 3.0)
    view = _View()
    see = lambda fr: fr.reshape(len(fr), -1)  # noqa: E731 — пиксели вместо зрения 2.3
    path = live.talk(tmp_path / "s001", 1001, 3.0, _Mic(eps), _Screen(), _Whisper(eps), view, see, _speech)
    assert path.exists() and (tmp_path / live.HEAD).exists()
    assert view.log["scene"] > 100 and view.log["expects"] >= len(eps)
    assert len(view.log["heard"]) >= len(eps) - 2 and all(" — про " in h for h in view.log["heard"])
    words = [w for w, _ in view.log["bond"]]
    assert set(words) <= {e.concepts[0] for e in eps} and len(words) >= len(eps) - 2
    assert all(0 < v < 1 for _, v in view.log["bond"])  # вероятность верного слова среди 22
    assert transcribe.load(tmp_path / "s001")[0].text.startswith("смотри")
    head = live.load_head(tmp_path, 256, 0)
    assert head.vocab and "смотри" in head.vocab


class _AskedError(Exception):
    """Остановка запуска сразу после выбора модели: до микрофона и окна не доходим."""


def test_live_takes_small_whisper(tmp_path, monkeypatch):
    """Живой разговор без --model берёт лёгкий small (ZEP-94)."""
    asked = []

    def load_model(size):
        asked.append(size)
        raise _AskedError

    monkeypatch.setattr(transcribe, "load_model", load_model)
    monkeypatch.setattr(live, "grown", lambda seed: SimpleNamespace(see=None))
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
    )
    assert max(view.log["level"]) == 0 and all(m for _, m in view.log["now"])
    assert not view.log["heard"]
