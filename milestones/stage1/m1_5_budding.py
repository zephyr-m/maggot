"""Веха 1.5 Почкование: три головы разные, а не копии.

  max_cka                  = max CKA между парами голов           < 0,7
  min_specialized_margin   = min(своя задача: голова − копия без специализации) ≥ 0
  first_head_max_loss_pp   = max относительной потери первой головы на 1.1–1.4 ≤ 5
Соперник: копии метакогниции с тем же шумом на общей родительской метакогниции, без своих задач
(их счёт — copy_scores; гипотеза Г6 питча, prereg/DEVIATIONS.md). Прогон — runs/experiments/budding.py.
"""

from itertools import combinations

import numpy as np

from milestones import thresholds as T
from milestones.metrics import linear_cka
from milestones.seeds import Criterion, check_single

NAME = "1.5 budding"
CRITERIA = [
    Criterion("max_cka", "<", T.BUD_CKA_MAX, T.WORST_SEED_TOL_FRAC),
    Criterion("min_specialized_margin", ">=", T.BUD_SPECIALIZED_MARGIN_MIN, T.WORST_SEED_TOL_FRAC),
    Criterion("first_head_max_loss_pp", "<=", T.BUD_FIRST_HEAD_LOSS_MAX_PP, T.WORST_SEED_TOL_PP),
]


def relative_loss_pp(before, after, higher_is_better=True):
    if higher_is_better:
        return 100 * (before - after) / abs(before)
    return 100 * (after - before) / abs(before)


def check(head_acts, spec_scores, copy_scores, first_before, first_after, higher_is_better):
    """head_acts: 3 массива [n, d] активаций голов на одних и тех же входах.
    spec_scores / copy_scores: счёт каждой головы на своей задаче (больше = лучше).
    first_before / first_after: метрики первой головы на 1.1–1.4 до и после почкования.
    higher_is_better: метрика -> bool."""
    ckas = {
        f"{i}-{j}": linear_cka(head_acts[i], head_acts[j]) for i, j in combinations(range(len(head_acts)), 2)
    }
    margins = np.asarray(spec_scores, float) - np.asarray(copy_scores, float)
    losses = {k: relative_loss_pp(first_before[k], first_after[k], higher_is_better[k]) for k in first_before}
    m = {
        "max_cka": max(ckas.values()),
        "min_specialized_margin": float(margins.min()),
        "first_head_max_loss_pp": max(losses.values()),
    }
    return check_single(NAME, m, CRITERIA, {"cka": ckas, "first_head_loss_pp": losses})
