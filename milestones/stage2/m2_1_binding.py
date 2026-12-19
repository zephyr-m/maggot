"""Веха 2.1 Связка граней (ZEP-22, питч рождения, шаг 5): звук, картинка и форма — одно событие.

Голова связки (heads/binding.py) учится ждать звук по смене картинки и по смене формы.
Зонд на отложенных сценах: та же сцена, звук в такт против сдвинутого во времени, AUC по
согласию грани со звуком. Картинку и форму вместе не учили — их связывает звук (перенос).
  min_sync_auc      = min AUC картинка↔звук, форма↔звук                     ≥ 0,8
  transfer_auc      = AUC картинка↔форма через звук                          ≥ 0,7
  min_untrained_gap = min по трём парам (AUC обученной − AUC необученной)    ≥ 0,2
Соперник: голова со случайными весами того же масштаба (без обучения).

2.1′ (ZEP-83) — связка без подсказки: смена кадра и удар развязаны. Кадры начала звука против
тихих кадров (дальше BIND_QUIET_FRAMES от звука) той же резкости: каждому кадру звука —
ближайший по резкости тихий (сопоставление по резкости, covariate matching). Голова видит знак
смены (heads.binding.motion). Соперник — BIND_CONTROL_HEADS случайных голов, их среднее.
  max_chance_offset  = max по картинке и форме |AUC случайных − 0,5|   ≤ BIND_CHANCE_MAX
  min_decoupled_gap  = min по картинке и форме (обученная − случайные) ≥ BIND_UNTRAINED_MARGIN_MIN
Прогон — runs/experiments/binding.py.
"""

import numpy as np

from milestones import thresholds as T
from milestones.metrics import auc
from milestones.seeds import Criterion, check_single

NAME = "2.1 binding"
PAIRS = ("picture", "shape", "transfer")
CRITERIA = [
    Criterion("min_sync_auc", ">=", T.BIND_SYNC_AUC_MIN, T.WORST_SEED_TOL_FRAC),
    Criterion("transfer_auc", ">=", T.BIND_TRANSFER_AUC_MIN, T.WORST_SEED_TOL_FRAC),
    Criterion("min_untrained_gap", ">=", T.BIND_UNTRAINED_MARGIN_MIN, T.WORST_SEED_TOL_FRAC),
]


def check(trained, untrained):
    """trained / untrained: {пара: AUC «в такт против сдвинутого»} для пар PAIRS."""
    m = {
        "min_sync_auc": min(trained["picture"], trained["shape"]),
        "transfer_auc": trained["transfer"],
        "min_untrained_gap": min(trained[k] - untrained[k] for k in PAIRS),
    }
    return check_single(NAME, m, CRITERIA, {"trained": dict(trained), "untrained": dict(untrained)})


NAME_DECOUPLED = "2.1′ binding without the cue"
FACETS = ("picture", "shape")
CRITERIA_DECOUPLED = [
    Criterion("max_chance_offset", "<=", T.BIND_CHANCE_MAX, T.WORST_SEED_TOL_FRAC),
    Criterion("min_decoupled_gap", ">=", T.BIND_UNTRAINED_MARGIN_MIN, T.WORST_SEED_TOL_FRAC),
]


def frames(feats, y):
    """Кадры сцены: начала звука и тихие кадры с какой-то сменой. y — начало звука по кадрам
    (heads.binding.onset). -> (звук, тихие) индексы."""
    on = np.flatnonzero(y > 0)
    quiet = np.ones(len(y), bool)
    for t in on:
        quiet[max(0, t - T.BIND_QUIET_FRAMES) : t + T.BIND_QUIET_FRAMES + 1] = False
    moving = np.linalg.norm(feats, axis=1) > 0
    return on, np.flatnonzero(quiet & moving)


def decoupled(head, test, facet):
    """AUC ожидания звука: кадры звука против тихих кадров той же резкости. test: [(feats, y)]."""
    pos, neg, s_pos, s_neg = [], [], [], []
    for feats, y in test:
        x = feats[facet]
        e, s = head.expect(facet, x), np.linalg.norm(x, axis=1)
        on, quiet = frames(x, y)
        pos += list(e[on])
        s_pos += list(s[on])
        neg += list(e[quiet])
        s_neg += list(s[quiet])
    order = np.argsort(s_neg)
    j = np.clip(np.searchsorted(np.asarray(s_neg)[order], s_pos), 0, len(order) - 1)
    matched = np.asarray(neg)[order][j]
    return auc(np.r_[pos, matched], np.r_[np.ones(len(pos)), np.zeros(len(matched))])


def check_decoupled(trained, controls):
    """trained: {грань: AUC}; controls: [{грань: AUC}] случайных голов."""
    chance = {f: float(np.mean([c[f] for c in controls])) for f in FACETS}
    m = {
        "max_chance_offset": max(abs(chance[f] - 0.5) for f in FACETS),
        "min_decoupled_gap": min(trained[f] - chance[f] for f in FACETS),
    }
    return check_single(NAME_DECOUPLED, m, CRITERIA_DECOUPLED, {"trained": dict(trained), "controls": chance})
