"""Сон ствола (задача 1.F, ZEP-15) и протокол вех С1–С4 (milestones/sleep.py).

День: ствол живёт в новом для себя мире (утроба с другой динамикой) и учит только
быструю память. Каждый клип дня кладётся в эпизодический буфер (гиппокамп).
Флаг ошибки ставится на кадр, где медленное ожидание ошиблось сильнее τ.

Давление сна (процесс S по Борбели): Σ max(0, e/τ − 1) по кадрам буфера, то есть
накопленные флаги вместе с силой удивления. Считается по медленному ожиданию:
это то, что ещё не закреплено.

Сон дозы d, вход снаружи закрыт:
  1. повтор: временной элемент учится на эпизодах дня вперемешку с образцами утробы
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

from milestones import stimuli
from trunk import Trunk, womb

BASE_EPOCHS = 20
RESOLVE_TOL = 0.01   # флаг снимается, если за эпоху повтора удивление упало меньше чем на 1%


def day_clips(seed, n, length=16, g=0.004, elasticity=0.8):
    """Новый для ствола мир: брошенный мяч падает по параболе и отскакивает от пола.

    В утробе предметы плыли по прямой или стояли; ускорения ствол ещё не видел.
    """
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        x, y = rng.uniform(0.1, 0.9), rng.uniform(0.5, 0.9)
        vx, vy = rng.uniform(-0.04, 0.04), rng.uniform(-0.01, 0.03)
        xs, ys = [], []
        for _ in range(length):
            xs.append(x); ys.append(y)
            vy -= g; x += vx; y += vy
            if y < 0.08:
                y, vy = 0.16 - y, -vy * elasticity
            if not 0.05 <= x <= 0.95:
                vx, x = -vx, float(np.clip(x, 0.05, 0.95))
        out.append(stimuli._clip_from_tracks([(np.array(xs), np.array(ys), 0.06, 1.0)], rng, 0.02))
    return out


class SleepingTrunk:
    """Протокол спящей модели: train_day(), accuracy(split), pressure(), sleep(dose)."""

    def __init__(self, trunk, womb_sample, seed, n_day=60, n_heldout=60):
        self.t = trunk
        self.womb_Z, self.womb_Y = trunk.transitions(womb_sample)
        self.day = day_clips(20_000 + seed, n_day)
        self.heldout = day_clips(30_000 + seed, n_heldout)
        self.rng = np.random.default_rng(seed)
        # τ фиксируется до дня: медиана медленной ошибки на кадрах нового мира
        self.tau = float(np.median(self._errors(self.day, fast=False)))
        self.buffer, self.flags = [], np.zeros(0, bool)

    # ---------- измерения ----------
    def _errors(self, clips, fast=True):
        t = self.t
        was, t.learning = t.learning, False
        saved = t.fast.K, t.fast.V
        if not fast:
            t.fast.clear()
        try:
            out = []
            for c in clips:
                t.reset()
                out += [t.step(f) for f in c][2:]
            return np.array(out)
        finally:
            t.fast.K, t.fast.V = saved
            t.learning = was
            t.reset()

    def accuracy(self, split):
        clips = self.day if split == "day" else self.heldout
        return float(np.mean(self._errors(clips) < self.tau) * 100)

    def _surprise(self):
        return np.maximum(0.0, self._errors(self.buffer, fast=False) / self.tau - 1.0)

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
        self.flags = self._surprise() > 0          # флаг: медленное ожидание ошиблось сильнее τ

    # ---------- сон ----------
    def sleep(self, dose):
        if dose <= 0 or not self.buffer:
            return
        t = self.t
        Zd, Yd = t.transitions(self.buffer)
        k = min(len(self.womb_Z), len(Zd))
        iw = self.rng.choice(len(self.womb_Z), k, replace=False)
        Z = np.concatenate([Zd, self.womb_Z[iw]])
        Y = np.concatenate([Yd, self.womb_Y[iw]])
        norms = {k_: np.linalg.norm(v) for k_, v in t.time.p.items()}
        prev = self._surprise()
        for _ in range(int(round(dose * BASE_EPOCHS))):          # 1. повтор
            t.train_time(Z, Y, 1, lr=1e-3, rng=self.rng)
            cur = self._surprise()
            # флаг разобран: удивление ушло или повтор его больше не уменьшает
            # (неустранимое: шум, непредсказуемое) — тогда он просто снимается
            self.flags &= ~((cur <= 0) | (prev - cur < RESOLVE_TOL * np.maximum(prev, 1e-12)))
            prev = cur
            if not self.flags.any():                              # давление сброшено: просыпаемся
                break
        for k_, v in t.time.p.items():                            # 2. перенормировка
            nv = np.linalg.norm(v)
            if nv > norms[k_] > 0:
                v *= norms[k_] / nv
        t.fast.clear()                                            # 3. уборка
        t.learning = True
        for c in self.buffer:
            t.reset()
            for f in c:
                t.step(f)
        t.reset()


_CACHE = {}


def make_sleeper(seed):
    """Фабрика для milestones.sleep.run_suite: ствол сида, проживший утробу."""
    if seed not in _CACHE:
        clips = womb.womb_clips(seed)
        _CACHE[seed] = (Trunk(seed).fit(clips), clips[::4])
    trunk, sample = _CACHE[seed]
    return SleepingTrunk(copy.deepcopy(trunk), sample, seed)
