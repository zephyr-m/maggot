"""Запись жизни (питч целостности, диск Б1, ZEP-138): кадры дня вне файла, копии по дням, nan не пишется."""

import logging
import threading

import numpy as np
import pytest

from heads.binding import Words
from heads.subconscious import Dreamer
from runs import live
from runs.live import life as L
from tests.runs.test_life import with_heads


class _Alarms(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.got = []

    def emit(self, record):
        self.got.append(record.getMessage())


@pytest.fixture
def alarms():
    log, handler = logging.getLogger("maggot"), _Alarms()
    log.addHandler(handler)
    yield handler.got
    log.removeHandler(handler)


def _eyes(i):
    return np.full((2, 8, 8, 3), i % 255, np.uint8)


def test_day_frames_are_appended_beside_life_not_into_it(tmp_path):
    """Given кадры дня для снов, When сохраняю после каждого слова, Then файл жизни не растёт от них,
    кадры дописываются в day.f32; сбой до ночи — кадры возвращаются; после ночи файла дня нет."""
    life = with_heads(tmp_path)
    dreamer = life.grow("subconscious/dreamer", Dreamer)
    dreamer.see(_eyes(0))
    life.save()
    small = (tmp_path / "life" / "life.npz").stat().st_size
    for i in range(1, 200):
        dreamer.see(_eyes(i))
        if i % 20 == 0:
            life.save()
    life.save()
    assert (tmp_path / "life" / "life.npz").stat().st_size < small * 1.1
    assert (tmp_path / "life" / L.DAY).stat().st_size == 200 * 2 * 8 * 8 * 3 * 4
    back = L.Life.open(tmp_path, 1001)  # сбой посреди дня: ночи не было
    assert len(back.get("subconscious/dreamer").day) == 200
    assert np.allclose(back.get("subconscious/dreamer").day[7], dreamer.day[7])
    back.begin("s001")
    back.close_day()  # ночь учит образ дня и отпускает кадры
    assert not (tmp_path / "life" / L.DAY).exists()
    assert L.Life.open(tmp_path, 1001).get("subconscious/dreamer").Z is not None


def test_nan_brain_is_not_written_and_old_life_stays(tmp_path, alarms):
    """Given мозг испортился (nan в связке слов), When сохраняю, Then отказ и тревога, на диске прошлая жизнь."""
    life = with_heads(tmp_path)
    head = life.grow("consciousness/words", lambda: Words(4, 1001))
    head.learn(["мяч"], np.ones(4))
    assert life.save()
    head.E[:] = np.nan
    assert not life.save()
    assert any("nan" in a for a in alarms)
    back = L.Life.open(tmp_path, 1001).get("consciousness/words")
    assert np.isfinite(back.E).all() and "мяч" in back.vocab
    assert not (tmp_path / "life" / "life.5.npz").exists()  # копии не сдвигались


def test_daily_copies_outlive_many_saves(tmp_path):
    """Given 7 дней по 10 слов, When испорчены файл и все копии слов, Then жизнь берётся из копии дня;
    копий дней ровно 5, отдельно от копий слов."""
    life = with_heads(tmp_path)
    head = life.grow("consciousness/words", lambda: Words(4, 1001))
    for day in range(1, 8):
        life.begin(f"s{day:03}")
        for _ in range(10):
            head.learn(["мяч"], np.ones(4))
            life.save()
        life.close_day()
    folder = tmp_path / "life"
    assert sorted(p.name for p in (folder / L.DAYS).iterdir()) == [f"day-{d}.npz" for d in range(3, 8)]
    for p in folder.glob("life*.npz"):
        p.write_bytes(b"broken")
    assert len(L.Life.open(tmp_path, 1001).days) == 7  # из копии последнего дня


def test_night_waits_for_the_last_word(alarms):
    """Given разговор дописывает сессию дольше срока, When выход, Then тревога, но ночь ждёт конца разговора."""
    idle = threading.Event()
    threading.Timer(0.3, idle.set).start()
    live.finish(idle, wait=0.05)
    assert idle.is_set() and any("не кончился" in a for a in alarms)
