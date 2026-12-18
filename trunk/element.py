"""Элемент различения: выдаёт не значение, а разницу между ожидаемым и увиденным.

Predictive coding по Rao & Ballard (1999), https://doi.org/10.1038/4580.
У элемента есть порождающие веса W: скрытое состояние r ожидает вход x̂ = W r.
Наверх уходит только ошибка e = x − x̂. Состояние r выводится итерациями,
которые гасят эту ошибку при априорном ожидании r̄ сверху (или из прошлого):

    r ← r + α (Wᵀ e − λ (r − r̄))

Обучение локальное, хеббово: ΔW = η e rᵀ (ошибка снизу × состояние сверху).
"""
import numpy as np


class DiffElement:
    def __init__(self, n_in, n_lat, rng, lam=0.05, eta=0.01):
        self.W = rng.normal(0, 1, (n_in, n_lat))
        self.W /= np.linalg.norm(self.W, axis=0, keepdims=True)
        self.lam, self.eta = lam, eta
        self._A = None

    def expect(self, r):
        """Что элемент ожидает увидеть при состоянии r."""
        return self.W @ r

    def infer(self, x, prior=None):
        """Вывести состояние r для входа x (или пачки входов [N, n_in]).

        Итерации выше линейны и сходятся к неподвижной точке
        (WᵀW + λI) r = Wᵀx + λ r̄; её и считаем сразу. Возвращает (r, e).
        """
        if self._A is None:
            n = self.W.shape[1]
            self._A = np.linalg.inv(self.W.T @ self.W + self.lam * np.eye(n))
        x = np.asarray(x, float)
        prior = np.zeros(x.shape[:-1] + (self.W.shape[1],)) if prior is None else prior
        r = (x @ self.W + self.lam * prior) @ self._A.T
        return r, x - r @ self.W.T

    def learn(self, e, r, eta=None):
        """Хеббово правило на ошибке, ΔW = η e rᵀ (для пачки — среднее);
        столбцы W держатся единичной длины."""
        e, r = np.atleast_2d(e), np.atleast_2d(r)
        self.W += (self.eta if eta is None else eta) * e.T @ r / len(e)
        self.W /= np.maximum(np.linalg.norm(self.W, axis=0, keepdims=True), 1e-8)
        self._A = None
