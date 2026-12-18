"""Одна новорождённая родительская метакогниция на сид на весь прогон pytest (ускорение CI, ZEP-51).

Рождение (`parent.gestation.born`) — самая дорогая часть быстрых тестов (~20 с на сид).
Раньше каждый модуль тестов растил свою родительскую метакогницию того же сида; теперь — один раз на процесс
(под pytest-xdist — один раз на воркер). Наружу всегда копия: тесты не делят состояние.
"""

import copy
import functools

from parent.gestation import born


@functools.cache
def _born(seed):
    return born(seed)


def newborn(seed):
    """Копия родительской метакогниции сида при рождении (неделя BIRTH, с SEEKING), выращенной один раз."""
    return copy.deepcopy(_born(seed))
