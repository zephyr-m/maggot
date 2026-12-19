"""Мозг сида при рождении — растим один раз на код, сиды — параллельно (ZEP-79).

Утроба закрыта (H1 подтверждена): родительская метакогниция сида при рождении зависит только
от сида, каналов утробы и кода `parent/`, `spine/`, `worlds/`. Поэтому:
  * кэш на диске — joblib.Memory (https://joblib.readthedocs.io/en/stable/memory.html):
    ключ — сид, каналы и отпечаток кода этих пакетов; код поменялся — мозг растёт заново;
  * сиды параллельно — joblib.Parallel (процессы loky), каждый сид детерминирован сам по себе.
Подтверждающие прогоны (confirm) тоже: кэш не повторяет прогон, а лишь не растит мозг дважды внутри него.
"""

import hashlib
import os
from pathlib import Path

from joblib import Memory, Parallel, delayed

from parent.gestation import born, womb_of
from runs.config import ROOT

CACHE = Path(os.environ.get("MAGGOT_BRAINS", Path(ROOT) / "runs" / "out" / "brains"))
CODE = ("parent", "spine", "worlds")  # от чего зависит мозг при рождении
JOBS = int(os.environ.get("MAGGOT_JOBS", "-1"))  # -1 — все ядра

_memory = Memory(CACHE, verbose=0)


def code_version():
    """Отпечаток кода, из которого растёт мозг: sha256 всех .py в CODE (и незакоммиченных тоже)."""
    h = hashlib.sha256()
    for pkg in CODE:
        for f in sorted((Path(ROOT) / pkg).rglob("*.py")):
            h.update(str(f.relative_to(ROOT)).encode())
            h.update(f.read_bytes())
    return h.hexdigest()


@_memory.cache
def _brain(seed, channels, _version):  # _version — только ключ кэша (отпечаток кода)
    return born(seed, womb_of(seed) if channels is None else womb_of(seed, channels=tuple(channels)))


def brain(seed, channels=None):
    """Родительская метакогниция сида при рождении: из кэша или вырастить и положить в кэш."""
    return _brain(seed, None if channels is None else tuple(channels), code_version())


def per_seed(fn, seeds):
    """fn(seed) для каждого сида параллельно, в порядке seeds. fn — функция модуля (её пиклят)."""
    seeds = list(seeds)
    if len(seeds) <= 1 or JOBS == 1:
        return [fn(s) for s in seeds]
    return Parallel(n_jobs=min(len(seeds), os.cpu_count() or 1) if JOBS < 0 else JOBS)(
        delayed(fn)(s) for s in seeds
    )


def grow(seeds, channels=None):
    """Вырастить мозги сидов параллельно, чтобы дальше они шли из кэша."""
    per_seed(_grow_one if channels is None else _Grow(channels), seeds)


def _grow_one(seed):
    brain(seed)


class _Grow:
    def __init__(self, channels):
        self.channels = tuple(channels)

    def __call__(self, seed):
        brain(seed, self.channels)
