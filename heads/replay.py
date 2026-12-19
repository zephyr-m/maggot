"""Ночь после рождения (ZEP-77, питч рождения Г7, Г9): подсознание переносит день из быстрой памяти.

Быстрая память эталона (parent.FastMemory, 4096 слотов) полна уже к концу первого дня, дальше
мир не учится (веха 2.0). Подсознание учится только во сне (subconscious.py), поэтому перенос —
его ночной навык, не новая голова. Эталон по-прежнему не учится (Г3): его медленные веса
те же, поправка подсознания идёт рядом с поправкой быстрой памяти.

Как: ночью подсознание проигрывает слоты дня (контекст → поправка кадра) вперемешку со снами
эталона об утробе (Parent.dream: контексты утробы, поправка 0). Линейная поправка по контексту
учится на обоих сразу (ридж по накопленной статистике всех ночей), быстрая память пустеет.
Без снов утробы общая поправка портит утробу (+33 % на сиде 1001), с ними — нет: так
чередуют новое и старое во сне дополнительные системы памяти (McClelland et al. 1995).
"""

import numpy as np

RIDGE = 1.0  # регуляризация ночной поправки (прототип на сиде 1001)


class _Memory:
    """Быстрая память эталона с поправкой подсознания: тот же интерфейс, что parent.FastMemory."""

    def __init__(self, fast, replay):
        self.fast, self.replay = fast, replay

    K = property(lambda s: s.fast.K, lambda s, v: setattr(s.fast, "K", v))
    V = property(lambda s: s.fast.V, lambda s, v: setattr(s.fast, "V", v))

    def __call__(self, k):
        return self.fast(k) + self.replay(k)

    def learn(self, k, err):
        self.fast.learn(k, err)

    def clear(self):
        self.fast.clear()


def attach(parent, replay):
    """Подсознание встаёт рядом с быстрой памятью эталона; медленные веса не трогает."""
    parent.fast = _Memory(parent.fast, replay)
    return parent


def dream_keys(parent, n, rng, shuffle=False):
    """Контексты снов эталона об утробе: те же ключи, что у быстрой памяти (два кадра подряд).
    shuffle — контроль УЗИ снов (ZEP-68): каждая ось образа перемешана между снами."""
    Z, _ = parent.dream(max(1, n // 4), rng=rng)  # dream: 4 шага на старт
    if shuffle:
        Z = np.column_stack([rng.permutation(col) for col in Z.T])
    m = len(parent.r_mean)
    k = np.c_[Z[:, :m] @ parent.space.W.T, Z[:, m : 2 * m] @ parent.space.W.T]
    return k / (np.linalg.norm(k, axis=1, keepdims=True) + 1e-8)


class Replay:
    """Ночная поправка подсознания: контекст → поправка кадра (линейно), копится по ночам."""

    def __init__(self, ridge=RIDGE):
        self.ridge, self.W, self.A, self.B = ridge, None, 0.0, 0.0

    def __call__(self, k):
        return 0.0 if self.W is None else np.r_[k, 1.0] @ self.W

    def night(self, parent, rng):
        """Ночь: слоты дня + сны утробы → поправка; быстрая память пустеет. Возвращает, сколько слотов было."""
        K = parent.fast.K
        if not len(K):
            return 0
        day = parent.fast.V + (
            0.0 if self.W is None else np.c_[K, np.ones(len(K))] @ self.W
        )  # память + выученное
        dreams = dream_keys(parent, len(K), rng)
        X = np.c_[np.r_[K, dreams], np.ones(len(K) + len(dreams))]
        Y = np.r_[day, np.zeros((len(dreams), day.shape[1]))]
        self.A, self.B = self.A + X.T @ X, self.B + X.T @ Y
        self.W = np.linalg.solve(self.A + self.ridge * np.eye(X.shape[1]), self.B)
        parent.fast.clear()
        return len(K)
