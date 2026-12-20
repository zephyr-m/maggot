"""Веха 2.7 «тянуться и брать» (питч world3d, шаг 5, Г4): захватов больше день ото дня, у спаренного — нет.

von Hofsten (1979, 1991): тянется к предмету с рождения, попадает и берёт к 4–5 мес. Доля захватов —
доля взмахов дня, после которых игрушка в сжатой ладони. Рост — средняя доля двух последних дней
минус двух первых. Соперник — спаренный (yoked control): учится по чужим ощущениям руки.
  grasp_gain    = рост доли захватов у привязанного               ≥ REACH_GRASP_GAIN_MIN
  yoked_margin  = рост привязанного − рост спаренного             ≥ REACH_YOKED_MARGIN_MIN
Прогон — runs/experiments/reach.py.
"""

import numpy as np

from milestones import thresholds as T
from milestones.seeds import Criterion, check_single

NAME = "2.7 reach"
NAME_PRIME = "2.7′ reach"  # без забывания в обратной модели (ZEP-111), те же пороги
EDGE = 2  # дней в начале и в конце, по которым считаем рост
CRITERIA = [
    Criterion("grasp_gain", ">=", T.REACH_GRASP_GAIN_MIN, T.WORST_SEED_TOL_FRAC),
    Criterion("yoked_margin", ">=", T.REACH_YOKED_MARGIN_MIN, T.WORST_SEED_TOL_FRAC),
]


def gain(share):
    """Рост доли захватов: последние EDGE дней против первых EDGE."""
    return float(np.mean(share[-EDGE:]) - np.mean(share[:EDGE]))


def check(tied, yoked, name=NAME):
    """tied, yoked: доля захватов по дням у привязанного и у спаренного."""
    m = {"grasp_gain": gain(tied), "yoked_margin": gain(tied) - gain(yoked)}
    return check_single(name, m, CRITERIA, {"grasp_share": {"tied": list(tied), "yoked": list(yoked)}})
