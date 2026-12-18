"""Один новорождённый ствол на сид на весь прогон pytest (ускорение CI, ZEP-51).

Рождение (`trunk.gestation.born`) — самая дорогая часть быстрых тестов (~20 с на сид).
Раньше каждый модуль тестов растил свой ствол того же сида; теперь — один раз на процесс
(под pytest-xdist — один раз на воркер). Наружу всегда копия: тесты не делят состояние.
"""

import copy
import functools

from trunk.gestation import born


@functools.cache
def _born(seed):
    return born(seed)


def newborn(seed):
    """Копия ствола сида при рождении (неделя BIRTH, с SEEKING), выращенного один раз."""
    return copy.deepcopy(_born(seed))
