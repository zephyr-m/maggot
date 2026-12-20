"""Мир в своём потоке (ZEP-146): микрофон не ждёт медленный мир, пропуски видны в тревоге."""

import logging
import threading
import time

import numpy as np

from runs import live
from runs.live.world import World
from tests.runs.test_live import _View


def test_slow_world_does_not_hold_microphone(caplog):
    """Given мир медленнее такта микрофона, When идут 40 тактов, Then микрофон не ждёт, мир догоняет
    самое свежее время, пропуски посчитаны и в тревоге."""
    seen = []

    def slow(t):
        time.sleep(0.05)
        seen.append(t)

    t0 = time.perf_counter()
    with caplog.at_level(logging.WARNING, logger="maggot"), World(slow) as clock:
        for k in range(1, 41):
            clock.at(k * 0.1)
        fed = time.perf_counter() - t0
    assert fed < 0.05  # 40 тактов микрофона — без ожидания мира
    assert seen[-1] == 4.0 and seen == sorted(seen)  # последний такт — самое свежее время
    assert clock.skipped == 40 - len(seen) > 0 and "мир не успевает" in caplog.text


def test_fast_world_sees_every_tick():
    """Given быстрый мир, When такты идут в темпе микрофона, Then мир видит каждый такт, как раньше."""
    seen = []
    with World(seen.append) as clock:
        for k in range(1, 11):
            clock.at(k * 0.1)
            time.sleep(0.01)
    assert len(seen) == 10 and clock.skipped == 0


def test_broken_frame_is_loud_and_world_goes_on(caplog):
    """Given кадр мира падает, When следующие такты, Then тревога с трассировкой, мир шагает дальше."""
    seen, done = [], threading.Event()

    def tick(t):
        if t == 0.1:
            raise RuntimeError("тряпка застряла")
        seen.append(t)
        done.set()

    with caplog.at_level(logging.ERROR, logger="maggot"), World(tick) as clock:
        clock.at(0.1)
        time.sleep(0.05)
        clock.at(0.2)
        done.wait(1)
    assert seen == [0.2] and "тряпка застряла" in caplog.text


def test_tap_feeds_world_in_its_thread():
    """Given живой микрофон, When блоки идут, Then такты Mind — в потоке мира, к концу — последний такт."""
    mind = live.Mind(None, [], None, _View())
    got = []
    mind.tick = lambda t: got.append((t, threading.current_thread().name))
    blocks = [np.zeros(live.record.BLOCK, np.int16)] * 5
    list(live._Tap(blocks, mind))
    assert got[-1][0] == 0.5 and {name for _, name in got} == {"world"}


def test_eyes_render_in_one_thread_whoever_asks():
    """Given 3D-комната (контекст GL — одного потока), When признак просит главный поток, а кадр — поток
    мира и поток Whisper, Then всё рисуется в потоке «eyes», без ошибки GL."""
    from types import SimpleNamespace  # noqa: PLC0415

    from worlds.postnatal.mother import schedule  # noqa: PLC0415

    see = lambda fr: np.asarray(fr, float).reshape(len(fr), -1)[:, ::128]  # noqa: E731
    source = live.Room3D(1001, see, real=False, body=False, glade=False)
    ep = schedule.make(1001, 0.3)[0]
    view = SimpleNamespace(room=lambda *a: None, mother=lambda *a: None)
    assert len(source.vec(ep)) == 32
    errors = []

    def other(t):
        try:
            source.show(ep, t, view)
        except Exception as e:
            errors.append(e)

    for name, t in (("world", ep.t0 + 0.2), ("whisper", ep.t0 + 0.4)):
        th = threading.Thread(target=other, args=(t,), name=name)
        th.start()
        th.join()
    assert errors == [] and source.room.frame > 0
