"""Первая голова (задача 1.E, ZEP-13): метакогниция, оценка собственной уверенности.

Живёт в диске heads/ (ZEP-17): головы стоят над родительской метакогницией и входят в такт
через порт «до кадра» (parent/mind/cycle.py, метод before), такт о них не знает.

Перед каждым кадром голова смотрит на внутреннее состояние родительской метакогниции (что она ожидает,
как быстро всё меняется, как сильно она ошибалась только что) и выдаёт
p = P(ошибка предсказания следующего кадра < τ). τ — медиана ошибки родительской метакогниции в утробе.
Сама голова — логистическая регрессия на этих признаках; учится на отдельных
клипах утробы, которых родительская метакогниция не видела (иначе ошибка занижена).

Голова видит и журнал спинного мозга (ZEP-44): сработал ли рефлекс и «больно» на прошлом
кадре (spine/reflex.py, FELT). Видит, но не запускает: в дугу сверху ничего не идёт.

Соперник для вехи 1.4 (та же сеть без головы): «сырой» логит log τ − log e_t —
«следующая ошибка будет как последняя»; к нему применяется temperature scaling.
"""

import numpy as np
from scipy.optimize import minimize

from parent import seeking
from parent.parent import CONTEXT
from spine.reflex import FELT
from worlds.prenatal import womb

JOURNAL = [FELT.index("reflex"), FELT.index("hurt")]  # что метакогниция видит из журнала дуги


def features(parent, command, e_hist, value=True):
    """Что голова видит перед кадром (нужен полный контекст, t ≥ CONTEXT): ожидание родительской метакогниции
    при копии команды, r_t и его сдвиг, log двух прошлых ошибок, журнал дуги прошлого кадра
    (рефлекс, «больно»), сигналы ценности прошлого кадра (SEEKING и валентность).
    Один путь для обучения головы (rollout) и для такта (parent/mind/cycle.py)."""
    r1, r0 = parent.rs[-1], parent.rs[-2]
    _, h = parent.expectation(command)
    le = np.log(np.array(e_hist[-2:]) + 1e-6)
    f_t = [h, r1, r1 - r0, le, [np.linalg.norm(r1 - r0), np.linalg.norm(r1)], parent.felts[-1][JOURNAL]]
    return np.concatenate([*f_t, seeking.signals(parent.values)] if value else f_t)


def rollout(parent, clip, value=True):
    """Пройти клип без обучения. Для каждого t ≥ CONTEXT вернуть (признаки до кадра t, ошибка на t, e_{t−1}).

    value=True: в признаках и сигналы SEEKING прошлого кадра (метакогниция видит ценность, §13)."""
    feats, errs, prev, e_hist = [], [], [], []
    body, felt = womb.body_of(clip), womb.felt_of(clip)
    with parent.frozen():
        parent.region = womb.source_of(clip)
        for t, f in enumerate(clip):
            if t >= CONTEXT:
                feats.append(features(parent, body[t, : womb.N_CMD], e_hist, value))
                prev.append(e_hist[-1])
            e = parent.step(f, body[t], felt[t])
            e_hist.append(e)
            if t >= CONTEXT:
                errs.append(e)
    return np.array(feats), np.array(errs), np.array(prev)


def collect(parent, clips, value=True):
    F, E, P = zip(*(rollout(parent, c, value) for c in clips), strict=True)
    return np.concatenate(F), np.concatenate(E), np.concatenate(P)


class ConfidenceHead:
    def __init__(self, l2=1e-3, value=True):
        """value: видеть ли сигналы SEEKING (ценность) рядом с состоянием родительской метакогниции."""
        self.l2, self.value = l2, value
        self.skills = {}  # навыки метакогниции (пока нет) — как у двух других голов (ZEP-140)

    def fit(self, parent, clips):
        X, E, _ = collect(parent, clips, self.value)
        self.tau = parent.tau(
            clips
        )  # то же, что медиана E: одно определение τ на всю родительскую метакогницию
        y = (self.tau > E).astype(float)
        sd = X.std(0)
        self.mu, self.sd = X.mean(0), np.where(sd > 1e-8, sd, 1.0)  # признак без разброса не взрывается
        Z = np.c_[(X - self.mu) / self.sd, np.ones(len(X))]

        def loss(w):
            s = Z @ w
            p = 1 / (1 + np.exp(-s))
            nll = np.mean(np.logaddexp(0, s) - y * s)
            g = Z.T @ (p - y) / len(y)
            reg = self.l2 * w[:-1]
            return nll + 0.5 * self.l2 * w[:-1] @ w[:-1], g + np.r_[reg, 0.0]

        # до самого минимума (задача выпуклая): иначе L-BFGS останавливается в разных точках
        # на разных машинах (BLAS), и results/ не пересобираются до 1e-7 (ZEP-44)
        opts = {"ftol": 1e-15, "gtol": 1e-10, "maxiter": 10_000}
        self.w = minimize(loss, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options=opts).x
        return self

    def before(self, parent, command, errs):
        """Порт такта «до кадра» (parent/mind/cycle.py): уверенность p в следующем кадре."""
        return {"confidence": float(self.prob(features(parent, command, errs, self.value)[None])[0])}

    def prob(self, X):
        s = np.c_[(X - self.mu) / self.sd, np.ones(len(X))] @ self.w
        return 1 / (1 + np.exp(-s))

    def raw_logits(self, prev_err):
        """Логит той же сети без головы: «следующая ошибка как последняя»."""
        return np.log(self.tau) - np.log(np.asarray(prev_err) + 1e-6)


def calibration_inputs(parent, head, clips):
    """Входы вехи 1.4 на отложенных клипах: (p головы, сырые логиты, реальные ошибки)."""
    X, E, P = collect(parent, clips, head.value)
    return head.prob(X), head.raw_logits(P), E
