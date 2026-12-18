"""Соперники вех стадии 1 (задача 1.D): фиксированы заранее.

Протокол предсказателя (для 1.1 и 1.3):
    reset()            — сбросить контекст (не память);
    step(frame) -> err — предсказать этот кадр по прошлым, вернуть MSE, затем учиться;
    learning: bool     — учиться ли в step.
Протокол кодировщика (для 1.2): embed(clip) -> вектор.
"""
import copy

import numpy as np


def mse(a, b):
    return float(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2))


class CopyLast:
    """«Следующий кадр = текущий»."""
    learning = False

    def reset(self):
        self.prev = None

    def step(self, frame):
        err = mse(frame, self.prev if self.prev is not None else np.zeros_like(frame))
        self.prev = frame
        return err


class Frozen:
    """Та же сеть, замороженная во время показа."""

    def __init__(self, model):
        self.model = copy.deepcopy(model)
        self.model.learning = False
        self.learning = False

    def reset(self):
        self.model.reset()

    def step(self, frame):
        return self.model.step(frame)


class OnlineAutoencoder:
    """Линейный автоэнкодер без предсказания: «ошибка» = ошибка реконструкции
    текущего кадра; учится онлайн (SGD)."""

    def __init__(self, dim=256, k=8, lr=0.05, seed=0):
        rng = np.random.default_rng(seed)
        self.E = rng.normal(0, 0.05, (k, dim))
        self.D = rng.normal(0, 0.05, (dim, k))
        self.lr, self.learning = lr, True

    def reset(self):
        pass

    def step(self, frame):
        x = np.asarray(frame, float).ravel()
        z = self.E @ x
        r = self.D @ z - x
        err = float(np.mean(r ** 2))
        if self.learning:
            gD = np.outer(r, z)
            gE = np.outer(self.D.T @ r, x)
            self.D -= self.lr * gD / len(x)
            self.E -= self.lr * gE / len(x)
        return err


class PixelEmbed:
    """Пиксельное расстояние: клип как плоский вектор."""

    def embed(self, clip):
        return np.asarray(clip, float).ravel()


class PCAAutoencoder:
    """Автоэнкодер (линейный, через PCA) на кадрах; клип = коды всех кадров подряд."""

    def __init__(self, k=16):
        self.k = k

    def fit(self, clips):
        X = np.concatenate([np.asarray(c, float).reshape(len(c), -1) for c in clips])
        self.mu = X.mean(0)
        _, _, vt = np.linalg.svd(X - self.mu, full_matrices=False)
        self.P = vt[: self.k]
        return self

    def embed(self, clip):
        X = np.asarray(clip, float).reshape(len(clip), -1)
        return ((X - self.mu) @ self.P.T).ravel()
