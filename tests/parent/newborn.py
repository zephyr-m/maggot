"""Одна новорождённая родительская метакогниция на сид на весь прогон pytest (ускорение CI, ZEP-51).

Рождение (`parent.gestation.born`) — самая дорогая часть быстрых тестов (~20 с на сид).
Раньше каждый модуль тестов растил свою родительскую метакогницию того же сида; теперь — один раз на процесс
(под pytest-xdist — один раз на воркер). Наружу всегда копия: тесты не делят состояние.
Растёт через кэш на диске `runs.brains.brain` (joblib, ключ — код `parent/`, `spine/`, `worlds/`):
CI хранит его между прогонами (actions/cache), и тесты начинают с рождения, а не с утробы.
"""

import copy
import functools

from runs.brains import brain


@functools.cache
def _born(seed):
    return brain(seed)


def newborn(seed):
    """Копия родительской метакогниции сида при рождении (неделя BIRTH, с SEEKING), выращенной один раз."""
    return copy.deepcopy(_born(seed))
