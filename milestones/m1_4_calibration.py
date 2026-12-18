"""Веха 1.4 Калибровка: знает, где не уверена.

Голова уверенности выдаёт p = P(ошибка предсказания < τ) для каждой отложенной
сцены; τ — медиана реальной ошибки, если не задана. Соперник: та же сеть с
temperature scaling вместо головы (T подбирается на первой половине сцен,
обе ECE считаются на второй).
  ece               ≤ 0,05
  ece − ECE(TS)     ≤ 0,01
"""
import numpy as np

from milestones import thresholds as T
from milestones.metrics import ece, fit_temperature, temperature_scaled_probs
from milestones.seeds import Criterion, check_single

NAME = "1.4 calibration"
CRITERIA = [
    Criterion("ece", "<=", T.CAL_ECE_MAX, T.WORST_SEED_TOL_FRAC),
    Criterion("ece_minus_ts", "<=", T.CAL_MARGIN_TS_MAX, T.WORST_SEED_TOL_FRAC),
]


def check(p_head, raw_logits, errors, seed, tau=None):
    """p_head: выход головы; raw_logits: логиты той же сети без головы (для TS);
    errors: реальная ошибка предсказания на тех же сценах."""
    p_head, raw_logits, errors = map(lambda a: np.asarray(a, float), (p_head, raw_logits, errors))
    tau = float(np.median(errors)) if tau is None else tau
    good = (errors < tau).astype(float)
    idx = np.random.default_rng(seed).permutation(len(errors))
    cal, test = idx[: len(idx) // 2], idx[len(idx) // 2:]
    t = fit_temperature(raw_logits[cal], good[cal])
    e_head = ece(p_head[test], good[test], T.CAL_BINS)
    e_ts = ece(temperature_scaled_probs(raw_logits[test], t), good[test], T.CAL_BINS)
    return check_single(NAME, {"ece": e_head, "ece_minus_ts": e_head - e_ts}, CRITERIA,
                        {"ece_ts": e_ts, "temperature": t, "tau": tau})
