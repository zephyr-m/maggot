"""Веха 1.3 Нарушение ожидания: удивляется невозможному.

Пары «возможное / невозможное» с одинаковыми кадрами до события; виды:
сквозь стену, исчезновение, телепорт. Удивление = средняя ошибка предсказания
на кадрах события (от события до конца клипа). Модель на тесте не учится.
  surprise_ratio      = ⟨удивление невозм.⟩ / ⟨удивление возм.⟩ ≥ 2
  pair_acc_pp         = % пар, где невозможное удивило сильнее     ≥ 85
  pair_acc_minus_copylast_pp                                     ≥ 10
Соперник «случайная родительская метакогниция» — запускается тем же check с другой фабрикой.
"""

import numpy as np

from milestones import thresholds as T
from milestones.baselines.rivals import CopyLast
from milestones.seeds import Criterion, check_single
from worlds import scenes

NAME = "1.3 violation of expectation"
CRITERIA = [
    Criterion("surprise_ratio", ">=", T.VOE_SURPRISE_RATIO_MIN, T.WORST_SEED_TOL_RATIO),
    Criterion("pair_acc_pp", ">=", T.VOE_PAIR_ACC_MIN_PP, T.WORST_SEED_TOL_PP),
    Criterion("pair_acc_minus_copylast_pp", ">=", T.VOE_MARGIN_COPYLAST_MIN_PP, T.WORST_SEED_TOL_PP),
]


def surprise(model, clip, ev):
    model.reset()
    errs = [model.step(f) for f in clip]
    return float(np.mean(errs[ev:]))


def score(model, pairs):
    was = getattr(model, "learning", False)
    model.learning = False
    try:
        sp = np.array([surprise(model, a, ev) for a, _, ev, _ in pairs])
        si = np.array([surprise(model, b, ev) for _, b, ev, _ in pairs])
    finally:
        model.learning = was
    kinds = np.array([k for *_, k in pairs])
    by_kind = {k: float(np.mean(si[kinds == k] > sp[kinds == k]) * 100) for k in T.VOE_KINDS}
    return float(si.mean() / max(sp.mean(), 1e-12)), float(np.mean(si > sp) * 100), by_kind


def make_pairs(seed, per_kind=30, noise=0.02):
    rng = np.random.default_rng(seed)
    return [(*scenes.voe_pair(k, rng, noise), k) for k in T.VOE_KINDS for _ in range(per_kind)]


def check(make_model, seed, per_kind=30, noise=0.02):
    """make_model(seed) -> предсказатель, уже прошедший «утробу» (только возможное).

    noise — шум тестовых кадров; 0.2 — трудная 1.3 без потолка для H3′ (ZEP-82).
    """
    pairs = make_pairs(seed, per_kind, noise)
    ratio, acc, by_kind = score(make_model(seed), pairs)
    _, acc_cl, _ = score(CopyLast(), pairs)
    m = {"surprise_ratio": ratio, "pair_acc_pp": acc, "pair_acc_minus_copylast_pp": acc - acc_cl}
    return check_single(NAME, m, CRITERIA, {"pair_acc_by_kind_pp": by_kind, "copylast_pair_acc_pp": acc_cl})
