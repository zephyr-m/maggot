"""Веха 1.2 Тест Бейтсона: различает по последствиям, а не по внешности.

200 пар (Pymunk): одно правило с разной внешностью / разные правила с похожей.
Счёт пары = −расстояние в пространстве родительской метакогниции; AUC «то же правило».
  auc                ≥ 0,85
  auc − AUC(пиксели) ≥ 0,15
  auc − AUC(автоэнкодер) ≥ 0,05
"""

import numpy as np

from milestones import thresholds as T
from milestones.baselines.rivals import PCAAutoencoder, PixelEmbed
from milestones.metrics import auc
from milestones.seeds import Criterion, check_single
from worlds import scenes

NAME = "1.2 bateson"
CRITERIA = [
    Criterion("auc", ">=", T.BATESON_AUC_MIN, T.WORST_SEED_TOL_FRAC),
    Criterion("auc_minus_pixel", ">=", T.BATESON_MARGIN_PIXEL_MIN, T.WORST_SEED_TOL_FRAC),
    Criterion("auc_minus_ae", ">=", T.BATESON_MARGIN_AE_MIN, T.WORST_SEED_TOL_FRAC),
]


def pair_auc(encoder, pairs):
    scores = []
    for a, b, *_ in pairs:
        ea, eb = encoder.embed(a), encoder.embed(b)
        scores.append(-float(np.linalg.norm(ea - eb)))
    return auc(scores, [p[2] for p in pairs])


def check(make_encoder, seed, n_pairs=T.BATESON_PAIRS):
    """make_encoder(seed) -> объект с embed(clip)."""
    rng = np.random.default_rng(seed)
    pairs = scenes.bateson_pairs(rng, n_pairs)
    # автоэнкодер учится на отдельных сценах того же мира, не на тестовых парах
    train = [c for p in scenes.bateson_pairs(np.random.default_rng(seed + 7919), 40) for c in p[:2]]
    a_model = pair_auc(make_encoder(seed), pairs)
    a_pix = pair_auc(PixelEmbed(), pairs)
    a_ae = pair_auc(PCAAutoencoder().fit(train), pairs)
    m = {"auc": a_model, "auc_minus_pixel": a_model - a_pix, "auc_minus_ae": a_model - a_ae}
    return check_single(NAME, m, CRITERIA, {"auc_pixel": a_pix, "auc_ae": a_ae})
