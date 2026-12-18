"""Первая голова (задача 1.E, ZEP-13): метакогниция, оценка собственной уверенности.

Перед каждым кадром голова смотрит на внутреннее состояние ствола (что он ожидает,
как быстро всё меняется, как сильно он ошибался только что) и выдаёт
p = P(ошибка предсказания следующего кадра < τ). τ — медиана ошибки ствола в утробе.
Сама голова — логистическая регрессия на этих признаках; учится на отдельных
клипах утробы, которых ствол не видел (иначе ошибка занижена).

Соперник для вехи 1.4 (та же сеть без головы): «сырой» логит log τ − log e_t —
«следующая ошибка будет как последняя»; к нему применяется temperature scaling.
"""

import numpy as np
from scipy.optimize import minimize

from trunk import womb


def rollout(trunk, clip):
    """Пройти клип без обучения. Для каждого t ≥ 2 вернуть (признаки до кадра t, ошибка на t, e_{t−1})."""
    was, trunk.learning = trunk.learning, False
    try:
        trunk.reset()
        feats, errs, prev = [], [], []
        e_hist = []
        body = womb.body_of(clip)
        for t, f in enumerate(clip):
            if t >= 2:
                r1, r0 = trunk.rs[-1], trunk.rs[-2]
                _, _z, h = trunk._expect_r(r1, r0, body[t, : womb.N_CMD])
                le = np.log(np.array(e_hist[-2:]) + 1e-6)
                feats.append(
                    np.concatenate([h, r1, r1 - r0, le, [np.linalg.norm(r1 - r0), np.linalg.norm(r1)]])
                )
                prev.append(e_hist[-1])
            e = trunk.step(f, body[t])
            e_hist.append(e)
            if t >= 2:
                errs.append(e)
        return np.array(feats), np.array(errs), np.array(prev)
    finally:
        trunk.learning = was
        trunk.reset()


def collect(trunk, clips):
    F, E, P = zip(*(rollout(trunk, c) for c in clips), strict=False)
    return np.concatenate(F), np.concatenate(E), np.concatenate(P)


class ConfidenceHead:
    def __init__(self, l2=1e-3):
        self.l2 = l2

    def fit(self, trunk, clips):
        X, E, _ = collect(trunk, clips)
        self.tau = float(np.median(E))
        y = (self.tau > E).astype(float)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8
        Z = np.c_[(X - self.mu) / self.sd, np.ones(len(X))]

        def loss(w):
            s = Z @ w
            p = 1 / (1 + np.exp(-s))
            nll = np.mean(np.logaddexp(0, s) - y * s)
            g = Z.T @ (p - y) / len(y)
            reg = self.l2 * w[:-1]
            return nll + 0.5 * self.l2 * w[:-1] @ w[:-1], g + np.r_[reg, 0.0]

        self.w = minimize(loss, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B").x
        return self

    def prob(self, X):
        s = np.c_[(X - self.mu) / self.sd, np.ones(len(X))] @ self.w
        return 1 / (1 + np.exp(-s))

    def raw_logits(self, prev_err):
        """Логит той же сети без головы: «следующая ошибка как последняя»."""
        return np.log(self.tau) - np.log(np.asarray(prev_err) + 1e-6)


def calibration_inputs(trunk, head, clips):
    """Входы вехи 1.4 на отложенных клипах: (p головы, сырые логиты, реальные ошибки)."""
    X, E, P = collect(trunk, clips)
    return head.prob(X), head.raw_logits(P), E


def scenes(seed):
    """Отложенные сцены сида: (клипы для головы, клипы для проверки). Ствол их не видел."""
    return womb.womb_clips(seed + 100), womb.womb_clips(seed + 200)
