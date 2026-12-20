"""Сбой не молчит (питч целостности, диск А, ZEP-137): микрофон, Whisper, потоки, окно MuJoCo."""

import contextlib
import logging
import queue
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from runs.live.game import Game
from runs.live.window import alarms
from worlds.postnatal.mother import record


@pytest.fixture(autouse=True)
def _quiet():
    """Журнал и excepthook — общие на процесс: после теста как были."""
    hook = threading.excepthook
    yield
    threading.excepthook = hook
    for h in logging.getLogger("maggot").handlers:
        h.close()
    logging.getLogger("maggot").handlers = []


class _View:
    def __init__(self):
        self.alarms = []

    def alarm(self, text):
        self.alarms.append(text)


def _log(tmp_path):
    view = _View()
    alarms(view, tmp_path / "live.log")
    return view


def test_sound_card_overflow_is_an_alarm(tmp_path, monkeypatch):
    """Given звуковая карта не успела, When колбэк получил overflow, Then тревога в окне и в файле, блок цел."""
    view = _log(tmp_path)
    got = {}

    class _Stream:
        def __init__(self, callback, **_):
            got["callback"] = callback

        def __enter__(self):
            block = np.ones((record.BLOCK, 1), np.int16)
            got["callback"](block, record.BLOCK, None, SimpleNamespace(input_overflow=True))
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(record, "sounddevice", SimpleNamespace(InputStream=_Stream))
    first = next(record.microphone())
    assert len(first) == record.BLOCK
    assert any("потерян" in a for a in view.alarms)
    assert "потерян" in (tmp_path / "live.log").read_text()


def test_lagging_queue_warns_once_until_it_catches_up(tmp_path):
    """Given очередь микрофона выросла за LAG, When читаем, Then одна тревога «отстаю», звук не теряется."""
    view = _log(tmp_path)
    blocks = queue.Queue()
    for i in range(record.LAG + 5):
        blocks.put(i)
    got = [b for _, b in zip(range(record.LAG + 5), record.lagging(blocks, 0.1), strict=False)]
    assert got == list(range(record.LAG + 5))
    assert sum("отстаю" in a for a in view.alarms) == 1


def test_whisper_thinks_in_its_own_thread_and_failure_is_an_alarm(tmp_path):
    """Given расшифровка долгая или падает, When фраза кончилась, Then такт не ждёт, сбой — тревога, close ждёт всё."""
    view = _log(tmp_path)
    release, threads = threading.Event(), []

    class _Model:
        calls = 0

        def transcribe(self, audio, **kw):
            threads.append(threading.current_thread().name)
            _Model.calls += 1
            if _Model.calls == 1:
                raise RuntimeError("Whisper упал")
            release.wait(5)
            w = SimpleNamespace(word=" мяч", start=0.0, end=0.5, probability=0.9)
            return [SimpleNamespace(words=[w])], None

    heard = []
    listener = record.Listener(_Model(), hear=heard.append, speech=lambda a, r: [(0.0, 0.1)])
    loud = np.ones(record.BLOCK, np.int16) * 3000
    for _ in range(2):  # две фразы: каждая длиннее LONGEST
        listener.buf = [np.asarray(loud, np.float32) / 32768] * (int(record.LONGEST * 10) - 1)
        listener(loud)  # такт отдал фразу и не ждёт её расшифровку
    assert heard == []
    release.set()
    listener.close()
    assert [w.text for w in heard] == ["мяч"] and set(threads) == {"whisper"}
    assert any("не разобрал" in a for a in view.alarms)


def test_crashed_thread_is_an_alarm_not_noise(tmp_path):
    """Given поток упал, When excepthook, Then одна строка тревоги в окне и трассировка в файле."""
    view = _log(tmp_path)

    def boom():
        raise ValueError("сломалось")

    t = threading.Thread(target=boom, name="голос")
    t.start()
    t.join()
    assert view.alarms == ["⚠️ поток «голос» упал: ValueError('сломалось')"]
    assert "Traceback" in (tmp_path / "live.log").read_text()


def test_world_steps_under_the_window_lock():
    """Given окно MuJoCo открыто, When мир шагает или гаснет свет, Then под замком окна (viewer.lock)."""
    locked = []

    class _Handle:
        def is_running(self):
            return True

        @contextlib.contextmanager
        def lock(self):
            locked.append(True)
            yield

        def sync(self):
            pass

    game = Game(lambda n: None, lambda on: None)
    game.handle = _Handle()
    light = SimpleNamespace(diffuse=np.ones(3), ambient=np.ones(3))
    game.room = SimpleNamespace(model=SimpleNamespace(vis=SimpleNamespace(headlight=light)))
    with game.lock():
        pass
    game.sleep(True)
    assert len(locked) == 2 and np.allclose(light.diffuse, 0.25)
    assert isinstance(Game(lambda n: None, lambda on: None).lock(), contextlib.nullcontext)
