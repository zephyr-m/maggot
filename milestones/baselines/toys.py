"""Игрушечные эталоны: показывают, что пороги вех достижимы и тест не сломан.
Это не родительская метакогниция. Родительская метакогниция появится в задаче 1.C и пройдёт те же тесты."""

import numpy as np

from milestones.baselines.rivals import mse


class MemoryPredictor:
    """Предсказывает следующий кадр по ближайшему запомненному переходу
    (два прошлых кадра -> следующий). Учится, просто запоминая переходы."""

    def __init__(self, max_items=20000):
        self.keys, self.vals = [], []
        self.learning, self.max_items = True, max_items
        self._K = None
        self.reset()

    def reset(self):
        self.hist = []

    def _key(self):
        a = self.hist[-2] if len(self.hist) > 1 else np.zeros_like(self.hist[-1])
        return np.concatenate([a.ravel(), self.hist[-1].ravel()]).astype(np.float32)

    def predict(self):
        if not self.hist or not self.keys:
            return None
        if self._K is None:
            self._K = np.stack(self.keys)
        d = ((self._K - self._key()) ** 2).sum(1)
        return self.vals[int(d.argmin())]

    def step(self, frame):
        frame = np.asarray(frame, np.float32)
        pred = self.predict()
        err = mse(frame, pred if pred is not None else np.zeros_like(frame))
        if self.learning and self.hist and len(self.keys) < self.max_items:
            self.keys.append(self._key())
            self.vals.append(frame)
            self._K = None
        self.hist.append(frame)
        return err

    def fit(self, clips):
        """Запомнить все переходы из клипов (без предсказания, быстро)."""
        for c in clips:
            self.reset()
            for frame in c:
                f = np.asarray(frame, np.float32)
                if self.hist:
                    self.keys.append(self._key())
                    self.vals.append(f)
                self.hist.append(f)
        self._K = None
        self.reset()
        return self


class PhysicsProbeEmbed:
    """Оракул для 1.2: смотрит только на траектории пятен (положения пиков),
    а не на яркость и размер. Показывает, что AUC ≥ 0,85 достижима на этих парах."""

    @staticmethod
    def _peaks(f, k=2):
        f = np.asarray(f, float)
        pad = np.pad(f, 1, constant_values=-np.inf)
        nb = np.stack(
            [
                pad[1 + dy : 1 + dy + f.shape[0], 1 + dx : 1 + dx + f.shape[1]]
                for dy in (-1, 0, 1)
                for dx in (-1, 0, 1)
                if dy or dx
            ]
        )
        is_max = (f >= nb.max(0)) & (f > 0.15)
        ys, xs = np.nonzero(is_max)
        order = np.argsort(-f[ys, xs])[:k]
        pts = sorted(zip(xs[order], ys[order], strict=True))
        while len(pts) < k:
            pts.append(pts[-1] if pts else (0, 0))
        return np.ravel(pts)

    def embed(self, clip):
        return np.concatenate([self._peaks(f) for f in clip]).astype(float)


class ToySleeper:
    """Заглушка спящей модели для проверки протокола С1–С4 (не модель сна).

    Днём копит флаги ошибок; сон дозы d переносит долю min(d, 1) накопленного
    в «консолидацию»: отложенная точность растёт, давление падает. harm задаёт
    вред от пробуждения в п. п., gain — прирост при полной дозе.
    """

    def __init__(self, seed, gain=4.0, harm=0.0, residual=0.1):
        self.rng = np.random.default_rng(seed)
        self.gain, self.harm, self.residual = gain, harm, residual
        self.base = 70 + self.rng.normal(0, 0.3)

    def train_day(self):
        self.flags, self.slept = 100.0, 0.0

    def accuracy(self, split):
        if split == "heldout":
            return self.base + self.gain * min(self.slept, 1.0) + self.rng.normal(0, 0.1)
        return 90.0 - self.harm * (self.slept > 0)

    def pressure(self):
        return self.flags

    def sleep(self, dose):
        self.slept = dose
        self.flags *= max(self.residual, 1 - dose)
