"""Зрение дозревает (питч «первые месяцы», шаг 1, Г1, Г5): навык после рождения поверх глаз эталона.

Глаза эталона (parent.space) учились в утробе и после рождения не учатся: предмет каждый раз
в новом месте, и узнают они его слабо. У младенца к 2–3 мес зрение дозревает двумя путями:
  - глаза следят за предметом (плавное слежение, smooth pursuit, растёт в 0–3 мес;
    von Hofsten & Rosander 1997): предмет держится в центре взгляда, где бы он ни был;
  - что за предмет, меняется медленнее, чем где он и как повёрнут (temporal contiguity,
    Wallis & Bülthoff 2001): медленные признаки потока кадров — SFA (slow feature analysis,
    Wiskott & Sejnowski 2002), готовый пакет `sklearn-sfa`.
Учится на дне без учителя: сцены мира и мобиль, который качает своя ножка (Г5). Эталон не трогаем.
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sksfa import SFA

FLOOR = 3 / 16  # нижняя доля кадра — пол: за ним глаза не следят (3 строки из 16, 12 из 64)
SEEN = 0.05  # яркость выше фона кроватки — предмет
PCA_DIM = 24  # сжатие перед квадратичным расширением (иначе 256² признаков)
SLOW = 48  # медленных признаков


def _blob(frame):
    """Предмет на кадре: яркость выше фона, без пола."""
    a = np.clip(np.asarray(frame, float) - SEEN, 0, None)
    a[-round(FLOOR * a.shape[0]) :] = 0
    return a


def visible(frame, min_mass=0.5):
    """Виден ли предмет (не за ширмой и не за краем)."""
    a = _blob(frame)
    return bool(a.sum() * (16 / a.shape[0]) ** 2 > min_mass)  # масса в пикселях кадра 16×16


def gaze(frame):
    """Куда смотрят глаза: центр предмета (строка, столбец) или None, если смотреть не на что."""
    a = _blob(frame)
    if a.sum() < 1e-6:
        return None
    rows, cols = np.indices(a.shape)
    return float((a * rows).sum() / a.sum()), float((a * cols).sum() / a.sum())


def follow(frames):
    """Глаза следят: кадр сдвинут так, что центр предмета в центре взгляда. frames: (T, S, S)."""
    frames = np.asarray(frames, np.float32)  # 64×64 после рождения (ZEP-96): float32 — вдвое меньше памяти
    s = frames.shape[-1]
    out = np.zeros_like(frames)
    for i, f in enumerate(frames):
        g = gaze(f)
        if g is None:
            continue  # смотреть не на что
        cy, cx = round(g[0]), round(g[1])
        big = np.zeros((2 * s, 2 * s), np.float32)
        big[s // 2 : s // 2 + s, s // 2 : s // 2 + s] = f
        out[i] = big[cy : cy + s, cx : cx + s]
    return out


class Vision:
    """Зрение: слежение → PCA → квадратичное расширение → SFA. Учится на потоке кадров дня."""

    def __init__(self, seed=0):
        self.model = make_pipeline(
            PCA(PCA_DIM, random_state=seed), PolynomialFeatures(2), SFA(SLOW, random_state=seed)
        )

    def learn(self, frames):
        """frames: (T, S, S) — поток дня подряд (медленность — по соседним кадрам)."""
        self.model.fit(follow(frames).reshape(len(frames), -1))
        return self

    def see(self, frames):
        """Признаки зрения кадров (T, SLOW)."""
        return self.model.transform(follow(frames).reshape(len(frames), -1))
