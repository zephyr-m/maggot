"""Веха 2.0 Рождение (ZEP-76, питч рождения, шаг 4): мир сменился, эталон нет.

Родительская метакогниция застыла на 36 нед; после рождения учатся только быстрая память
(и головы). Первый день — «на руках» (сердце мамы слышно, мир тихий), потом мир шире (Г2).
  parent_drift   = 1, если отпечаток медленных весов изменился за дни          ≤ 0
  excess_ratio   = (ошибка − потолок сжатия) в мире / то же в утробе, при рождении ≤ 1,5
  recovery_pp    = падение ошибки на отложенных сценах мира за дни, %          ≥ 5
  womb_loss_pp   = рост ошибки на отложенной утробе за дни, %                   ≤ 5
  heart_corr     = корреляция ожидания сердца с сердцем «на руках»              ≥ 0,5
Потолок сжатия — ошибка восстановления кадра из латентов: ниже него ожидание не опустится,
поэтому «шок» меряем как ошибку над ним. Мост «на руках» против резкой смены — отчёт (details).
Прогон — runs/experiments/birth.py.
"""

import numpy as np

from milestones import thresholds as T
from milestones.seeds import Criterion, check_single

NAME = "2.0 birth"
CRITERIA = [
    Criterion("parent_drift", "<=", T.BIRTH_PARENT_DRIFT_MAX, 0.0),
    Criterion("excess_ratio", "<=", T.BIRTH_EXCESS_RATIO_MAX, T.WORST_SEED_TOL_RATIO),
    Criterion("recovery_pp", ">=", T.BIRTH_RECOVERY_MIN_PP, T.WORST_SEED_TOL_PP),
    Criterion("womb_loss_pp", "<=", T.BIRTH_WOMB_LOSS_MAX_PP, T.WORST_SEED_TOL_PP),
    Criterion("heart_corr", ">=", T.BIRTH_HEART_CORR_MIN, T.WORST_SEED_TOL_FRAC),
]


def check(fp_before, fp_after, womb, world, heart, details=None):
    """womb, world: {"floor": потолок сжатия, "birth": ошибка при рождении, "end": после дней};
    heart: (ожидание сердца, сердце) по кадрам «на руках»; details — отчёт (мост против резкой смены)."""
    exp, got = (np.asarray(a, float) for a in heart)
    m = {
        "parent_drift": int(fp_before != fp_after),
        "excess_ratio": (world["birth"] - world["floor"]) / (womb["birth"] - womb["floor"]),
        "recovery_pp": 100 * (1 - world["end"] / world["birth"]),
        "womb_loss_pp": 100 * (womb["end"] / womb["birth"] - 1),
        "heart_corr": float(np.corrcoef(exp, got)[0, 1]),
    }
    return check_single(NAME, m, CRITERIA, details)
