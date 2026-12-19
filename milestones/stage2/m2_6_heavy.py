"""Веха 2.6 Тяжёлое бьёт сильнее (питч «первые месяцы», шаг 4, Г4, ZEP-57): громкость удара по виду.

Ожидание громкости (heads.binding.Loudness) учится на ударах дня. Зонд — отложенные удары: настоящий
звук против звука удара предмета другой тяжести (тяжёлый слышен как лёгкий, лёгкий — как тяжёлый;
Baillargeon 1995: младенец ждёт, что большой предмет толкнёт сильнее). Удивление = |ожидание − звук|.
Соперник «без вида» ждёт среднюю громкость: у него зонд на уровне случая.
  pair_acc_pp      = % ударов, где подменённый звук удивил сильнее, через зрение   ≥ 80
  eyes_margin_pp   = то же через зрение − через глаза эталона                       ≥ 5
  chance_offset_pp = |без вида − 50|                                                 ≤ 10
Прогон — runs/experiments/heavy.py.
"""

import numpy as np

from milestones import thresholds as T
from milestones.seeds import Criterion, check_single

NAME = "2.6 heavy"
CRITERIA = [
    Criterion("pair_acc_pp", ">=", T.HEAVY_PAIR_ACC_MIN_PP, T.WORST_SEED_TOL_PP),
    Criterion("eyes_margin_pp", ">=", T.HEAVY_EYES_MARGIN_MIN_PP, T.WORST_SEED_TOL_PP),
    Criterion("chance_offset_pp", "<=", T.HEAVY_CHANCE_MAX_PP, T.WORST_SEED_TOL_PP),
]


def swapped(loud, heavy, rng):
    """Подмена: каждому удару — громкость случайного удара предмета другой тяжести."""
    heavy = np.asarray(heavy, bool)
    return np.array([loud[rng.choice(np.flatnonzero(heavy != h))] for h in heavy])


def pair_acc(expect, loud, fake):
    """% ударов, где подменённый звук дальше от ожидания, чем настоящий."""
    return float(np.mean(np.abs(expect - fake) > np.abs(expect - loud)) * 100)


def check(acc):
    """acc: {"vision", "eyes", "blind"} — % пар зонда."""
    m = {
        "pair_acc_pp": acc["vision"],
        "eyes_margin_pp": acc["vision"] - acc["eyes"],
        "chance_offset_pp": abs(acc["blind"] - 50.0),
    }
    return check_single(NAME, m, CRITERIA, {"acc_pp": dict(acc)})
