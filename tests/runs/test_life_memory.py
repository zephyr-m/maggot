"""Память жизни (питч целостности, диск Б2, ZEP-139): сны всей жизни, карта голоса, отчёт, возраст, 2D."""

import json

import numpy as np

from heads import consciousness as C
from heads.binding import MEMORY, Words
from heads.subconscious import Dreamer
from runs import live
from runs.live import doze, report
from runs.live import life as L
from tests.runs.test_life import with_heads


def _day(dreamer, value, n=12, rng=None):
    rng = rng or np.random.default_rng(value)
    for _ in range(n):
        dreamer.see(np.clip(value + rng.integers(-5, 5, (2, 8, 8, 3)), 0, 255).astype(np.uint8))


def test_dreams_keep_the_whole_life_not_only_today(tmp_path):
    """Given день 1 тёмный, день 2 светлый, When две ночи, Then образ дообучен, точки обоих дней в нём,
    и среди снов есть тёмные — сон помнит не только сегодня."""
    dreamer = Dreamer(axes=4)
    life = with_heads(tmp_path, {"subconscious/dreamer": dreamer})
    _day(dreamer, 40)
    life.night()
    _day(dreamer, 220)
    life.night()
    assert dreamer.day == [] and dreamer.seen == 24 and len(dreamer.Z) == 24
    dreams = dreamer.dream(200, np.random.default_rng(3)).reshape(200, -1).mean(1)
    assert (dreams < 130).any() and (dreams > 130).any()


def test_old_one_day_image_moves_into_life_and_short_day_waits(tmp_path):
    """Given образ прежнего вида (PCA одного дня), When ночь жизни, Then прежние кадры входят в новый образ;
    день короче осей образа — ждёт следующей ночи, а не теряется."""
    dreamer = Dreamer(axes=4)
    _day(dreamer, 40)
    dreamer.night()  # как было до ZEP-139: образ одного дня
    dreamer.day = []
    _day(dreamer, 220, n=2)
    assert dreamer.grow() and len(dreamer.Z) == 12 + 2
    short = Dreamer(axes=4)
    _day(short, 100, n=2)
    assert not short.grow() and len(short.day) == 2


def test_voice_map_stays_bounded_and_keeps_best():
    """Given много повторов, When карта полна, Then проб не больше VOICE_KEEP, лучшие и похвала на месте."""
    skill = C.Voice()
    for i in range(C.VOICE_KEEP + 300):
        skill.babbled(np.full((3, 2), i), np.full((3, 4), i))
    skill.best["мяч"] = np.ones((3, 2))
    assert len(skill.poses) == len(skill.heard) == C.VOICE_KEEP and skill.seen == C.VOICE_KEEP + 300
    assert skill.recall(np.zeros((3, 4))).shape == (3, 2) and "мяч" in skill.best


def test_report_remembers_words_beyond_last_pairs():
    """Given «мяч» назван раз, потом MEMORY+10 других пар, When отчёт, Then «мяч» всё ещё в списке."""
    head = Words(4, 1001)
    head.learn(["мяч"], np.ones(4))
    for i in range(MEMORY + 10):
        head.learn(["кот"], np.array([0.0, 1.0, float(i % 3), 0.0]))
    assert all(head.vocab["мяч"] not in ids for ids, _ in head.memory)  # «мяча» уже нет в памяти пар
    assert {"мяч", "кот"} <= set(report.known(head))


def test_short_sessions_do_not_age_him(tmp_path):
    """Given три пробных запуска по минуте и один день 20 мин, When считаю возраст, Then ему 1 день."""
    life = L.Life(tmp_path, 1001)
    for m in (1.0, 1.0, 20.0, 1.0):
        life.lived("s", m)
    assert life.age == 1 and doze.months(life) == 1 / doze.DAY_MONTH


def test_flat_session_only_reads_life(tmp_path):
    """Given 2D-сессия, When сохраняю, Then файл жизни не пишется, на панели «2D — без записи»."""
    life = with_heads(tmp_path, {"consciousness/words": Words(4, 1001)})
    life.readonly = True
    assert not life.save() and not (tmp_path / "life").exists()
    assert "2D — без записи" in report.vitals(life)


def test_journal_written_after_session(tmp_path):
    """Given папка сессий, When сессия кончилась, Then journal.json обновлён сам."""
    live._journal(tmp_path)
    assert json.loads((tmp_path / "journal.json").read_text())["total"]["experience_h"] == 0
