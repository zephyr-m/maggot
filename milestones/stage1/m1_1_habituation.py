"""Веха 1.1 Привыкание: на постоянное молчит, на новое реагирует.

20 повторов одного стимула одним потоком, затем новый. Ошибка повтора = средняя ошибка
предсказания по кадрам клипа.
  drop_pp     = 100 · (1 − e20 / e1)        ≥ 80
  recovery_pp = 100 · e_new / e1            ≥ 70
Соперники (в details): та же сеть замороженная; автоэнкодер без предсказания.
"""

import numpy as np

from milestones import thresholds as T
from milestones.baselines.rivals import Frozen, OnlineAutoencoder
from milestones.seeds import Criterion, check_single
from worlds import scenes

NAME = "1.1 habituation"
CRITERIA = [
    Criterion("drop_pp", ">=", T.HAB_DROP_MIN_PP, T.WORST_SEED_TOL_PP),
    Criterion("recovery_pp", ">=", T.HAB_RECOVERY_MIN_PP, T.WORST_SEED_TOL_PP),
]


def curve(model, a, b, repeats=T.HAB_REPEATS):
    """Один непрерывный поток: A, A, …, A (repeats раз), затем B."""
    model.reset()
    return np.array([float(np.mean([model.step(f) for f in clip])) for clip in [a] * repeats + [b]])


def measure(model, a, b):
    e = curve(model, a, b)
    return {"drop_pp": 100 * (1 - e[-2] / e[0]), "recovery_pp": 100 * e[-1] / e[0]}, e


def check(make_model, seed, with_rivals=True):
    """make_model(seed) -> предсказатель по протоколу baselines.rivals."""
    rng = np.random.default_rng(seed)
    a, b = scenes.habituation_clip(rng), scenes.habituation_clip(rng)
    model = make_model(seed)
    details = {}
    if with_rivals:
        details["frozen"], _ = measure(Frozen(model), a, b)
        details["autoencoder"], _ = measure(OnlineAutoencoder(seed=seed), a, b)
    metrics, e = measure(model, a, b)
    details["curve"] = e.tolist()
    return check_single(NAME, metrics, CRITERIA, details)
