"""Веха 2.4 Связка «что» (питч «первые месяцы», шаг 2, Г2, ZEP-87): звук удара ждёт картинку этого предмета.

Связь звук ↔ картинка (heads.binding.What) учится на ударах дня. Зонд — отложенные удары сцен с одним
предметом: для каждого звука своя картинка против картинки удара другого понятия, AUC по согласию.
Картинка — через зрение 2.3 (heads/vision.py) или через глаза эталона. Контроль — связь, выученная
на перемешанных парах (звук одного удара, картинка другого): у неё зонд на уровне случая.
  what_auc        = AUC через зрение                         ≥ 0,7
  eyes_margin     = AUC через зрение − через глаза эталона    ≥ 0,15
  chance_offset   = |AUC перемешанных − 0,5|                  ≤ 0,1
2.4′ (ZEP-89) — тот же зонд и те же пороги на дне WHAT_PRIME_DAY_MINUTES (больше ударов).
Прогон — runs/experiments/what.py.
"""

import numpy as np

from milestones import thresholds as T
from milestones.metrics import auc
from milestones.seeds import Criterion, check_single

NAME = "2.4 what"
NAME_PRIME = "2.4′ what, long day"
CRITERIA = [
    Criterion("what_auc", ">=", T.WHAT_AUC_MIN, T.WORST_SEED_TOL_FRAC),
    Criterion("eyes_margin", ">=", T.WHAT_EYES_MARGIN_MIN, T.WORST_SEED_TOL_FRAC),
    Criterion("chance_offset", "<=", T.WHAT_CHANCE_MAX, T.WORST_SEED_TOL_FRAC),
]


def own_vs_other(match, concepts, rng):
    """AUC: match (n, n) — согласие звука i с картинкой j; чужая — случайный удар другого понятия."""
    concepts = np.asarray(concepts)
    pos, neg = [], []
    for i, c in enumerate(concepts):
        others = np.flatnonzero(concepts != c)
        pos.append(match[i, i])
        neg.append(match[i, others[rng.integers(len(others))]])
    return auc(np.r_[pos, neg], np.r_[np.ones(len(pos)), np.zeros(len(neg))])


def check(aucs, name=NAME):
    """aucs: {"vision", "eyes", "shuffled"} — AUC зонда."""
    m = {
        "what_auc": aucs["vision"],
        "eyes_margin": aucs["vision"] - aucs["eyes"],
        "chance_offset": abs(aucs["shuffled"] - 0.5),
    }
    return check_single(name, m, CRITERIA, {"auc": dict(aucs)})
