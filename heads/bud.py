"""Почкование (ZEP-17, питч почкования, PR 3): на 36 нед места заполняются копиями метакогниции.

Net2Net (Chen, Goodfellow & Shlens 2016). Метакогниция — логистическая регрессия; чтобы у голов
был скрытый слой (иначе CKA вехи 1.5 бессмыслен), он вставляется тождественно
(Net2DeeperNet): h = z · I, где z — нормированные признаки. Линейный слой с единичной матрицей
сохраняет функцию точно: копия без шума выдаёт тот же p, что метакогниция (до 1e-12).
Малый шум на скрытом слое разрывает симметрию, дальше каждая голова учится своему.

Родительская метакогниция к почкованию уже выросла (parent.gestation.BUD_WEEK) и больше
не меняется: учатся только головы (питч, Rabbit holes: «метакогниция поплывёт»).
"""

import numpy as np

from heads.consciousness import Consciousness
from heads.subconscious import Subconscious
from parent.gestation import BUD_WEEK


def _sigmoid(s):
    return 1 / (1 + np.exp(-s))


class Bud:
    """Голова-почка: нормировка как у метакогниции, скрытый слой W1, логистический выход."""

    def __init__(self, mu, sd, W1, w, b):
        self.mu, self.sd, self.W1, self.w, self.b = mu, sd, W1, w, float(b)

    def hidden(self, x):
        """Скрытый слой на признаках x (один кадр или пачка)."""
        return ((np.asarray(x, float) - self.mu) / self.sd) @ self.W1

    def __call__(self, x):
        """(выход p, скрытый слой h) на признаках одного кадра."""
        h = self.hidden(x)
        return float(_sigmoid(h @ self.w + self.b)), h

    def learn(self, X, y, steps=50, lr=0.1, l2=0.1):
        """Своя задача: логистическая потеря по всей пачке, учатся скрытый слой и выход.
        l2 — прунинг (гипотеза Г9 питча): неиспользуемые связи скрытого слоя усыхают к нулю."""
        Z = (np.asarray(X, float) - self.mu) / self.sd
        y = np.asarray(y, float)
        for _ in range(steps):
            H = Z @ self.W1
            g = (_sigmoid(H @ self.w + self.b) - y) / len(y)
            gw, gb = H.T @ g + l2 * self.w, g.sum()
            gW1 = Z.T @ np.outer(g, self.w) + l2 * self.W1
            self.w, self.b, self.W1 = self.w - lr * gw, self.b - lr * gb, self.W1 - lr * gW1
        return self


def deeper(meta):
    """Net2DeeperNet: метакогниция со вставленным тождественным скрытым слоем (та же функция)."""
    return Bud(meta.mu.copy(), meta.sd.copy(), np.eye(len(meta.mu)), meta.w[:-1].copy(), meta.w[-1])


def bud(nest, parent, noise=0.01, seed=0):
    """Заполнить места 2 и 3 копиями метакогниции (шум noise на скрытом слое) и дать им задачи:
    место 2 — подсознание (subconscious.py), место 3 — сознание (consciousness.py).
    Возвращает nest."""
    if parent.week < BUD_WEEK:
        raise ValueError(f"почкование на {BUD_WEEK} нед, а сейчас {parent.week}")
    if nest.meta is None:
        raise ValueError("почковаться не из чего: метакогниции на месте 1 нет")
    rng = np.random.default_rng(seed)
    buds = []
    for _ in nest.places:
        b = deeper(nest.meta)
        b.W1 = b.W1 + noise * rng.normal(size=b.W1.shape) / np.sqrt(len(b.W1))
        buds.append(b)
    nest.places = {"subconscious": Subconscious(buds[0]), "consciousness": Consciousness(buds[1])}
    return nest
