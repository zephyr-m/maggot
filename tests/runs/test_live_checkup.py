"""УЗИ живого после ночи (ZEP-142): зонды вех на копии жизни, без порогов, в журнал дня и в отчёт."""

import functools
import logging

import numpy as np

from heads.binding import Words
from runs.live import checkup
from runs.live.report import checked
from tests.runs.test_life import with_heads
from tests.runs.test_permanence import _Memoryless
from worlds.room3d import hide

FAST = {"real": False, "body": False, "glade": False}


def _see(frames):
    """Зрение для теста: каждый 128-й пиксель кадра 64×64 — 32 признака."""
    return np.asarray(frames, float).reshape(len(frames), -1)[:, ::128]


def _fast(monkeypatch):
    monkeypatch.setattr(checkup, "POOL", 2)
    monkeypatch.setattr(checkup, "FRAMES", 2)
    monkeypatch.setattr(checkup, "TRIALS", 4)
    monkeypatch.setattr(checkup.permanence.T, "PERM_TRIALS", 1)
    monkeypatch.setattr(checkup.permanence.hide, "trial", functools.partial(hide.trial, **FAST))


def test_checkup_measures_living_skills_without_changing_life(tmp_path, monkeypatch):
    """Given жизнь со связкой слов и метакогницией, When УЗИ живого, Then у 2.2, 2.3, 2.9 — числа,
    у вех без навыка в жизни — причина, голоса нет — так и сказано, а связка слов жизни не тронута."""
    _fast(monkeypatch)
    words = Words(32, 1001)
    words.learn(["мяч"], np.ones(32))
    life = with_heads(tmp_path, {"consciousness/words": words})
    life.parts["parent"] = _Memoryless()
    before = words.W.copy()
    out = checkup.run(life, _see, **FAST)
    assert 0 <= out["2.2"]["metrics"]["acc_pp"] <= 100 and out["2.2"]["chance_pp"] == 25
    assert 0 <= out["2.3"]["metrics"]["vision_pp"] <= 100
    assert "surprise_ratio" in out["2.9"]["metrics"]
    assert "skip" in out["2.8"] and all("skip" in out[k] for k in checkup.SKIP)
    assert np.array_equal(words.W, before) and out["seconds"] > 0


def test_broken_probe_is_loud_and_others_go_on(tmp_path, monkeypatch, caplog):
    """Given зонд 2.9 падает, When УЗИ живого, Then в итоге — ошибка, в тревоге — строка, остальные зонды идут."""
    _fast(monkeypatch)
    life = with_heads(tmp_path)
    life.parts["parent"] = _Memoryless()

    def broken(*a, **k):
        raise RuntimeError("тряпка застряла")

    monkeypatch.setattr(checkup.permanence, "permanence", broken)
    with caplog.at_level(logging.ERROR, logger="maggot"):
        out = checkup.run(life, _see, **FAST)
    assert "тряпка застряла" in out["2.9"]["error"] and "веха 2.9" in caplog.text
    assert "skip" in out["2.2"] and "metrics" in out["2.3"]  # слов нет — так и сказано; зрение меряется


def test_checkup_after_night_only_for_real_day(tmp_path):
    """Given УЗИ подключено, When сессия от 5 мин закрылась, Then итог — в журнале дня и в отчёте;
    When пробный запуск короче 5 мин, Then УЗИ не делается."""
    life = with_heads(tmp_path)
    life.checkup = lambda life: {
        "2.2": {"metrics": {"acc_pp": 40.0}, "chance_pp": 25.0},
        "2.8": {"skip": "нет"},
    }
    for session, minutes in (("s001", 2.0), ("s002", 6.0)):
        life.begin(session)
        life.clock = minutes * 60
        life.close_day()
    assert "checkup" not in life.days[0] and life.days[1]["checkup"]["2.2"]["metrics"]["acc_pp"] == 40.0
    text = "\n".join(checked(life))
    assert (
        "день 2" in text and "40.00 % (случайно — 25 %)" in text and "2.8 голос: ближе лепета — нет" in text
    )


def test_probe_failure_logs_traceback(tmp_path, monkeypatch, caplog):
    """Given зонд падает, When УЗИ живого, Then в журнале тревоги — трассировка, где упало (ZEP-145)."""
    _fast(monkeypatch)
    life = with_heads(tmp_path)
    life.parts["parent"] = _Memoryless()
    monkeypatch.setattr(checkup.permanence, "permanence", lambda *a, **k: {}["нет"])
    with caplog.at_level(logging.ERROR, logger="maggot"):
        checkup.run(life, _see, **FAST)
    assert any(r.exc_info for r in caplog.records) and "Traceback" in caplog.text
