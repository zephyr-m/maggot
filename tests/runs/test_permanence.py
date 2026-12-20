"""Веха 2.9 «постоянство объекта» (ZEP-121): удивление по пробам пряток, мозг как есть."""

import functools

import numpy as np

from milestones.stage2 import m2_9_permanence as m29
from runs.experiments import permanence
from worlds.room3d import hide


def test_check_needs_surprise_over_both_possible_and_control():
    """Given «невозможно» удивляет сильнее «возможно» и контроля в каждой пробе, Then веха пройдена;
    Given «невозможно» и контроль одинаковы (памяти о спрятанном нет), Then провал по контролю."""
    ok = m29.check([1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0], [1.0, 1.1, 0.9, 1.0])
    assert ok.passed and ok.metrics["pair_acc_pp"] == 100.0
    blind = m29.check([1.0] * 4, [1.5] * 4, [1.5] * 4)
    assert not blind.passed and blind.metrics["control_ratio"] == 1.0 and blind.metrics["pair_acc_pp"] == 0.0


class _Memoryless:
    """Модель без памяти: ошибка — яркость кадра (что видит сейчас, то и «удивляет»)."""

    learning = True

    def reset(self):
        pass

    def step(self, frame):
        return float(np.mean(frame))


def test_memoryless_brain_cannot_tell_impossible_from_control(monkeypatch):
    """Given мозг без памяти, When пробы пряток, Then «невозможно» и контроль удивляют одинаково
    (кадры после подъёма те же) — веха как есть проваливается по контролю."""
    monkeypatch.setattr(permanence, "brain", lambda seed: _Memoryless())
    monkeypatch.setattr(permanence.T, "PERM_TRIALS", 1)
    fast = functools.partial(hide.trial, real=False, body=False, glade=False)
    monkeypatch.setattr(permanence.hide, "trial", fast)
    res = permanence.permanence(1001)
    trials = res.details["trials"]
    assert np.isclose(trials["impossible"][0], trials["control"][0], atol=1e-3)
    assert not res.passed
