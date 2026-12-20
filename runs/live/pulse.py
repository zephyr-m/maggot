"""Пульс и такт голов живого режима (ZEP-129, ZEP-141): что Maggot чувствует и кто ведёт прямо сейчас.

Как в утробе (питч целостности, Г1 — выбор Zephyr «как в утробе»): копия родительской метакогниции
смотрит на те же кадры, что глаза в 3D-комнате (кадр 16×16 серым, room3d.to_parent — как в вехе 2.9),
и сама не учится. Через порт голов (heads.nest.Nest, такт parent/mind/cycle.py) к ней подключены три
головы жизни: метакогниция оценивает уверенность, подсознание тихо подсказывает и копит день (учится
ночью), сознание учит свой быстрый слой и решает фокус. Её SEEKING (Panksepp; parent/seeking.py) отдаёт:
  * удивление — ошибка ожидания в единицах τ утробы (1 — как обычно);
  * любопытство — прогресс обучения региона (Oudeyer & Kaplan 2007), ≥ 0;
  * скука — влечение SEEKING ∈ (0, 1]: 1 — всё привычно, хочется нового.
Без голов (heads=None) — только чувства, как было до ZEP-141.
"""

import copy

from heads.consciousness import INSIGHT, PAIN
from heads.nest import Nest
from parent.mind.cycle import Cycle
from worlds.room3d import room as room3d

WHY = {PAIN: "больно", INSIGHT: "подсказало подсознание"}  # почему сознание держит фокус (панель)


class Pulse:
    """Копия родительской метакогниции, которая только смотрит, и такт трёх голов жизни на ней."""

    def __init__(self, parent, heads=None):
        self.parent = copy.deepcopy(parent)
        self.parent.learning = False
        if self.parent.seeking is not None:
            self.parent.seeking.reset()
        self.parent.reset()
        self.cycle = None
        if heads is not None:  # головы жизни — сами, не копии: учатся и пишутся в жизнь
            port = Nest.of(heads["metacognition"], heads["subconscious"], heads["consciousness"])
            self.cycle = Cycle(self.parent, port)
        self.now, self.caught, self.lead = {}, False, None  # caught: сознание взяло этот кадр в фокус

    def reset(self):
        """Новый эпизод — новый контекст ожидания (как новая проба в вехах)."""
        if self.cycle is not None:
            self.cycle.reset()
        else:
            self.parent.reset()

    def see(self, eyes):
        """Кадр двух глаз (2, H, W, 3) uint8 → удивление, любопытство, скука; с головами — и фокус."""
        frame = room3d.to_parent(eyes)
        if self.cycle is None:
            self.parent.step(frame)
        else:
            out, _ = self.cycle.tick(frame)
            focus = out["focus"]
            self.caught = focus is not None and focus.source == "consciousness" and focus.age == 0
            self.lead = None if focus is None else WHY.get(focus.content, "что-то в мире удивило")
        if self.parent.values:
            v = self.parent.values[-1]
            self.now = {"surprise": v["surprise"], "curiosity": v["progress"], "boredom": v["drive"]}
            if self.cycle is not None:
                self.now["lead"] = self.lead
