"""Метрики для вех: AUC, ECE, temperature scaling, линейная CKA."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata


def auc(scores, labels):
    """ROC AUC через ранги (Манн — Уитни). labels: 1 = положительный класс."""
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    r = rankdata(s)
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ece(probs, outcomes, n_bins=10):
    """Expected Calibration Error для бинарного исхода (Guo et al., 2017)."""
    p, o = np.asarray(probs, float), np.asarray(outcomes, float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - o[m].mean())
    return float(total)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def fit_temperature(logits, outcomes):
    """Temperature scaling: одна T > 0, минимум NLL."""
    z, o = np.asarray(logits, float), np.asarray(outcomes, float)

    def nll(log_t):
        p = np.clip(_sigmoid(z / np.exp(log_t)), 1e-7, 1 - 1e-7)
        return -np.mean(o * np.log(p) + (1 - o) * np.log(1 - p))

    return float(np.exp(minimize_scalar(nll, bounds=(-5, 5), method="bounded").x))


def temperature_scaled_probs(logits, temperature):
    return _sigmoid(np.asarray(logits, float) / temperature)


def linear_cka(x, y):
    """Линейная CKA (Kornblith et al., 2019). x, y: [n_примеров, n_признаков]."""
    x = np.asarray(x, float) - np.mean(x, 0)
    y = np.asarray(y, float) - np.mean(y, 0)
    hsic = np.linalg.norm(x.T @ y) ** 2
    return float(hsic / (np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)))
