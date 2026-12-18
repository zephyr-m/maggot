"""Метрики и правило вердикта по сидам."""
import hashlib
import os

import numpy as np
import pytest

from milestones import metrics as M
from milestones.seeds import Criterion, aggregate, check_single, rliable_iqm


def test_auc():
    assert M.auc([1, 2, 3, 4], [0, 0, 1, 1]) == 1.0
    assert M.auc([4, 3, 2, 1], [0, 0, 1, 1]) == 0.0
    assert M.auc([1, 1, 1, 1], [0, 1, 0, 1]) == 0.5


def test_ece_and_temperature():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 2, 20000)
    y = (rng.random(z.size) < 1 / (1 + np.exp(-z))).astype(float)
    assert M.ece(1 / (1 + np.exp(-z)), y) < 0.02          # калиброван
    over = 4 * z                                            # самоуверен
    assert M.ece(1 / (1 + np.exp(-over)), y) > 0.08
    t = M.fit_temperature(over, y)
    assert 3 < t < 5
    assert M.ece(M.temperature_scaled_probs(over, t), y) < 0.02


def test_linear_cka():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 20))
    assert M.linear_cka(x, x) == pytest.approx(1.0)
    assert M.linear_cka(x, x @ np.linalg.qr(rng.normal(size=(20, 20)))[0] * 3) == pytest.approx(1.0)
    assert M.linear_cka(x, rng.normal(size=(500, 20))) < 0.2


C = [Criterion("acc", ">=", 80.0, 1.0)]


def _res(vals):
    return [check_single("x", {"acc": v}, C) for v in vals]


def test_rule_mean_and_worst_seed():
    assert aggregate(_res([82, 82, 79.5])).passed          # худший в пределах 1 п. п.
    assert not aggregate(_res([85, 85, 78.9])).passed      # худший ниже на 1,1
    assert not aggregate(_res([80.5, 79.5, 79.5])).passed  # среднее ниже порога


def test_rule_lower_is_better():
    c = [Criterion("ece", "<=", 0.05, 0.01)]
    ok = [check_single("y", {"ece": v}, c) for v in (0.03, 0.04, 0.059)]
    bad = [check_single("y", {"ece": v}, c) for v in (0.02, 0.02, 0.061)]
    assert aggregate(ok).passed and not aggregate(bad).passed


def test_mean_minus_std_rule():
    c = [Criterion("gain_pp", ">=", 2.0, 1.0)]
    r = [check_single("s1", {"gain_pp": v}, c) for v in (2.1, 2.2, 2.0)]
    assert aggregate(r, require_mean_minus_std_positive=("gain_pp",)).passed
    noisy = [check_single("s1", {"gain_pp": v}, c) for v in (-3.0, 1.5, 9.0)]
    assert not aggregate(noisy, require_mean_minus_std_positive=("gain_pp",)).passed


def test_rliable_summary():
    out = rliable_iqm([0.8, 0.9, 0.85], reps=200)
    assert out["iqm"] == pytest.approx(0.85)
    assert out["ci95"][0] <= 0.85 <= out["ci95"][1]


# Предрегистрация: пороги меняются только отдельным коммитом с причиной.
# Правишь milestones/thresholds.py — обнови хеш здесь же, в том же коммите.
FROZEN_SHA256 = "c3c59f1bec4f4365373ff0e7861fdec964938403a2af8c17298c337872e084b6"


def test_thresholds_frozen():
    p = os.path.join(os.path.dirname(__file__), "..", "milestones", "thresholds.py")
    with open(p, "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == FROZEN_SHA256, (
            "Пороги изменены. Это допускается только отдельным коммитом с причиной; "
            "обнови FROZEN_SHA256 в том же коммите.")
