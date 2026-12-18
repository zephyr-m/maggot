"""Сон ствола (задача 1.F, ZEP-15) и протокол вех С1–С4 (milestones/stage1/sleep.py).

День: ствол живёт в новом для себя мире (утроба с другой динамикой) и учит только
быструю память. Каждый клип дня кладётся в эпизодический буфер (гиппокамп).
Флаг ошибки ставится на кадр, где медленное ожидание ошиблось сильнее τ.

Давление сна (процесс S по Борбели): Σ max(0, e/τ − 1) по кадрам буфера, то есть
накопленные флаги вместе с силой удивления. Считается по медленному ожиданию:
это то, что ещё не закреплено.

Сон дозы d, вход снаружи закрыт:
  0. сновидения: ствол сам разворачивает сцены из «образа утробы» своим нынешним
     ожиданием (generative replay, Shin et al. 2017). Это то, что он знал до дня;
     хранить саму утробу не нужно.
  1. повтор: временной элемент учится на эпизодах дня вперемешку со сновидениями
     (чтобы не забыть старое; Complementary Learning Systems). Бюджет — d · BASE_EPOCHS эпох;
     повтор кончается раньше, когда ошибка повтора перестаёт падать (давление сброшено);
  2. перенормировка (Tononi & Cirelli): веса временного элемента возвращаются к норме,
     какой она была до сна, — без потери контраста;
  3. уборка: быстрая память пересобирается поверх нового медленного ожидания
     (старые поправки считались от старого ожидания и стали бы неверны).

Точность = % кадров, где ошибка предсказания < τ; τ — медиана ошибки ствола в утробе.
"""

import copy

import numpy as np

from trunk.gestation import born
from trunk.trunk import CONTEXT
from worlds import scenes
from worlds.prenatal import womb

BASE_EPOCHS = 20
RESOLVE_TOL = 0.01  # флаг снимается, если за эпоху повтора удивление упало меньше чем на 1%


class SleepingTrunk:
    """Протокол спящей модели: train_day(), accuracy(split), pressure(), sleep(dose)."""

    def __init__(self, trunk, seed, n_day=60, n_heldout=60, womb_sample=None):
        """womb_sample: если дан, вместо сновидений повторяются настоящие клипы утробы."""
        self.t = trunk
        self.womb = trunk.transitions(womb_sample) if womb_sample is not None else None
        self.day = scenes.day_clips(20_000 + seed, n_day)
        self.heldout = scenes.day_clips(30_000 + seed, n_heldout)
        self.rng = np.random.default_rng(seed)
        # τ фиксируется до дня: та же τ ствола, измеренная медленным ожиданием на мире дня
        self.tau = trunk.tau(self.day, slow=True)
        self.buffer, self.flags = [], np.zeros(0, bool)

    # ---------- измерения ----------
    def _errors(self, clips, slow=False):
        """Ошибки на кадрах с полным контекстом по всем клипам."""
        return np.concatenate([self.t.errors(c, slow)[CONTEXT:] for c in clips])

    def accuracy(self, split):
        clips = self.day if split == "day" else self.heldout
        return float(np.mean(self._errors(clips) < self.tau) * 100)

    def _surprise(self):
        return np.maximum(0.0, self._errors(self.buffer, slow=True) / self.tau - 1.0)

    def pressure(self):
        """Неразобранные флаги, каждый с силой своего удивления."""
        if not self.buffer:
            return 0.0
        return float(np.sum(self._surprise()[self.flags]))

    # ---------- день ----------
    def train_day(self):
        t = self.t
        t.learning = True
        for c in self.day:
            t.reset()
            for f in c:
                t.step(f)
            self.buffer.append(c)
        t.reset()
        self.flags = self._surprise() > 0  # флаг: медленное ожидание ошиблось сильнее τ

    # ---------- сон ----------
    def sleep(self, dose):
        if dose <= 0 or not self.buffer:
            return
        t = self.t
        Zd, Yd = t.transitions(self.buffer)
        if self.womb is None:  # 0. сновидения
            Zw, Yw = t.dream(len(Zd) // 4 + 1, steps=4, rng=self.rng)
        else:
            Zw, Yw = self.womb
        iw = self.rng.choice(len(Zw), min(len(Zw), len(Zd)), replace=False)
        Z = np.concatenate([Zd, Zw[iw]])
        Y = np.concatenate([Yd, Yw[iw]])
        norms = {k_: np.linalg.norm(v) for k_, v in t.time.p.items()}
        prev = self._surprise()
        for _ in range(round(dose * BASE_EPOCHS)):  # 1. повтор
            t.train_time(Z, Y, 1, lr=1e-3, rng=self.rng)
            cur = self._surprise()
            # флаг разобран: удивление ушло или повтор его больше не уменьшает
            # (неустранимое: шум, непредсказуемое) — тогда он просто снимается
            self.flags &= ~((cur <= 0) | (prev - cur < RESOLVE_TOL * np.maximum(prev, 1e-12)))
            prev = cur
            if not self.flags.any():  # давление сброшено: просыпаемся
                break
        for k_, v in t.time.p.items():  # 2. перенормировка
            nv = np.linalg.norm(v)
            if nv > norms[k_] > 0:
                v[...] *= norms[k_] / nv  # на месте: v — массив ствола
        t.fast.clear()  # 3. уборка
        t.learning = True
        for c in self.buffer:
            t.reset()
            for f in c:
                t.step(f)
        t.reset()


_CACHE = {}


def make_sleeper(seed, dreams=True):
    """Фабрика для milestones.stage1.sleep.run_suite: ствол сида, проживший утробу.
    dreams=False: вместо сновидений повторяется четверть настоящих клипов утробы."""
    if seed not in _CACHE:
        clips = womb.womb_clips(seed)
        _CACHE[seed] = (born(seed, clips), clips[::4])
    trunk, sample = _CACHE[seed]
    return SleepingTrunk(copy.deepcopy(trunk), seed, womb_sample=None if dreams else sample)
