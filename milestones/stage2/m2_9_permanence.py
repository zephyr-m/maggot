"""Веха 2.9 «постоянство объекта» (питч permanence, ZEP-121): удивляется, если под тряпкой пусто.

Baillargeon (1987): к 3,5–4,5 мес младенец дольше смотрит, когда спрятанный на глазах предмет
«исчез». Прятки — worlds/room3d/hide.py: игрушку накрыли тряпкой, подождали, подняли.
«Возможно» — она на месте, «невозможно» — её тайно убрали, контроль — её не было с начала
(кадры после подъёма у «невозможно» и контроля те же: разница только в том, что он видел до пряток).
Удивление = средняя ошибка предсказания от подъёма тряпки до конца пробы (как в 1.3). Модель не учится.
  surprise_ratio = ⟨удивление невозм.⟩ / ⟨удивление возм.⟩     ≥ PERM_SURPRISE_RATIO_MIN
  control_ratio  = ⟨удивление невозм.⟩ / ⟨удивление контроля⟩  ≥ PERM_CONTROL_RATIO_MIN
  pair_acc_pp    = % проб, где невозм. удивило сильнее обоих     ≥ PERM_PAIR_ACC_MIN_PP
Прогон — runs/experiments/permanence.py.
"""

import numpy as np

from milestones import thresholds as T
from milestones.seeds import Criterion, check_single

NAME = "2.9 object permanence"
CRITERIA = [
    Criterion("surprise_ratio", ">=", T.PERM_SURPRISE_RATIO_MIN, T.WORST_SEED_TOL_RATIO),
    Criterion("control_ratio", ">=", T.PERM_CONTROL_RATIO_MIN, T.WORST_SEED_TOL_RATIO),
    Criterion("pair_acc_pp", ">=", T.PERM_PAIR_ACC_MIN_PP, T.WORST_SEED_TOL_PP),
]


def surprise(model, frames, lift):
    """Ошибка предсказания модели (протокол step(кадр) → ошибка) от кадра lift до конца пробы."""
    model.reset()
    errs = [model.step(f) for f in frames]
    return float(np.mean(errs[lift:]))


def check(possible, impossible, control):
    """Удивление по пробам (по одному числу на пробу) для трёх исходов."""
    p, i, c = (np.asarray(x, float) for x in (possible, impossible, control))
    m = {
        "surprise_ratio": float(i.mean() / p.mean()),
        "control_ratio": float(i.mean() / c.mean()),
        "pair_acc_pp": float(100 * np.mean((i > p) & (i > c))),
    }
    details = {"trials": {"possible": p.tolist(), "impossible": i.tolist(), "control": c.tolist()}}
    return check_single(NAME, m, CRITERIA, details)
