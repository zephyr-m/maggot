"""Рабочая память первой головы: несколько слотов, в каждом один кусок (ZEP-27).

Готовое устройство, не своё:
  * буферы ACT-R (Anderson 2007): у каждого модуля свой буфер, в буфере один кусок
    (chunk), и только через буферы модули говорят друг с другом;
  * глобальное рабочее пространство (Baars 1988; Dehaene & Changeux 2011,
    https://doi.org/10.1016/j.neuron.2011.03.018): кандидаты соревнуются за место,
    победитель держится (воспламенение) и виден всем участникам такта сразу.

Слоты (их мало, как у человека, Cowan 2001):
  * situation — что сейчас: состояние родительской метакогниции r_t, регион, ошибка в единицах τ;
  * focus     — на что обращено внимание: самый удивительный регион;
  * goal      — что интересно: регион с наибольшим прогрессом обучения (SEEKING).
Цель до рождения только держится и видна, действий по ней нет (§5).

Соревнование: новый кусок занимает слот, если его сила не меньше силы того, кто
в слоте, а та гаснет на каждом такте в decay раз (угасание буфера, как активация
в ACT-R). Так фокус держится на событии, пока не случится что-то сильнее, а кусок,
который никто не подтверждает, угасает ниже floor и забывается: слот пустеет.
"""

from dataclasses import dataclass, replace
from typing import Any

SLOTS = ("situation", "focus", "goal")


@dataclass(frozen=True)
class Chunk:
    """Кусок в слоте: что лежит, кто положил, с какой силой, сколько тактов держится."""

    content: Any
    source: str
    strength: float
    age: int = 0


class Workspace:
    def __init__(self, decay=0.8, floor=1e-3):
        """decay — во сколько раз за такт гаснет сила куска в слоте; floor — ниже этой силы
        кусок забывается."""
        self.decay, self.floor = decay, floor
        self.clear()

    def clear(self):
        self.slots = dict.fromkeys(SLOTS)

    def held(self, slot):
        """Сила куска в слоте сейчас, с учётом угасания (0 — слот пуст)."""
        c = self.slots[slot]
        return 0.0 if c is None else c.strength * self.decay**c.age

    def offer(self, slot, content, strength, source):
        """Предложить кусок в слот. True — занял слот (сильнее того, кто там держится)."""
        if float(strength) < self.held(slot):
            return False
        self.slots[slot] = Chunk(content, source, float(strength))
        return True

    def tick(self):
        """Конец такта: всё, что держится, стареет на один такт; угасшее забывается."""
        self.slots = {k: c and replace(c, age=c.age + 1) for k, c in self.slots.items()}
        self.slots = {k: c if self.held(k) >= self.floor else None for k, c in self.slots.items()}

    def broadcast(self):
        """Что видят все участники такта: слот → кусок (или None)."""
        return dict(self.slots)
