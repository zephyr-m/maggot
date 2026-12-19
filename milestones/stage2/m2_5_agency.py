"""Веха 2.5 «Это сделал я» (питч «первые месяцы», шаг 3, Г3): толчков больше, когда мобиль привязан.

Опыт Rovee-Collier (1969): покой → обучение (ножка привязана к мобилю) → угасание. Темп толчков —
доля кадров, где начинается вспышка лепета ножки. Мера обучения — темп при обучении / в покое
(learning ratio); у Rovee-Collier выучил тот, у кого ≥ 1,5. Соперник — спаренный младенец (yoked
control, Watson 1972): мобиль качается так же часто, но не от его ножки.
  learning_ratio       = обучение / покой у привязанного                       ≥ 1,5
  yoked_margin         = learning_ratio привязанного − спаренного               ≥ 0,3
Прогон — runs/experiments/agency.py.
"""

from milestones import thresholds as T
from milestones.seeds import Criterion, check_single

NAME = "2.5 agency"
HANDS = "2.5 agency hands"  # тот же опыт на руках в 3D (ZEP-105, runs/experiments/hands.py), те же пороги
CRITERIA = [
    Criterion("learning_ratio", ">=", T.AGENCY_LEARNING_RATIO_MIN, T.WORST_SEED_TOL_FRAC),
    Criterion("yoked_margin", ">=", T.AGENCY_YOKED_MARGIN_MIN, T.WORST_SEED_TOL_FRAC),
]


def ratio(rate):
    """Темп при обучении / в покое; rate — темп толчков по фазам (покой, обучение, угасание)."""
    return rate[1] / max(rate[0], 1e-12)


def check(tied, yoked, name=NAME):
    """tied, yoked: темп толчков по фазам у привязанного и у спаренного; name — вариант вехи."""
    m = {"learning_ratio": ratio(tied), "yoked_margin": ratio(tied) - ratio(yoked)}
    return check_single(name, m, CRITERIA, {"kick_rate": {"tied": list(tied), "yoked": list(yoked)}})
