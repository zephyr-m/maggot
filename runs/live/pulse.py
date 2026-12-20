"""Пульс живого режима: что Maggot чувствует прямо сейчас — удивление, любопытство, скука.

Как УЗИ (ultrasound/), только вживую: копия родительской метакогниции смотрит на те же кадры, что
глаза в 3D-комнате (кадр 16×16 серым, room3d.to_parent — как в вехе 2.9), и ничего не учит. Её SEEKING
(Panksepp; parent/seeking.py) отдаёт на каждый кадр:
  * удивление — ошибка ожидания в единицах τ утробы (1 — как обычно);
  * любопытство — прогресс обучения региона (Oudeyer & Kaplan 2007), ≥ 0;
  * скука — влечение SEEKING ∈ (0, 1]: 1 — всё привычно, хочется нового.
Сам мозг в жизни пульс не трогает: копия, learning выключен.
"""

import copy

from worlds.room3d import room as room3d


class Pulse:
    """Копия родительской метакогниции, которая только смотрит (числа — для панели «Жизнь»)."""

    def __init__(self, parent):
        self.parent = copy.deepcopy(parent)
        self.parent.learning = False
        if self.parent.seeking is not None:
            self.parent.seeking.reset()
        self.parent.reset()
        self.now = {}

    def reset(self):
        """Новый эпизод — новый контекст ожидания (как новая проба в вехах)."""
        self.parent.reset()

    def see(self, eyes):
        """Кадр двух глаз (2, H, W, 3) uint8 → обновить удивление, любопытство и скуку."""
        self.parent.step(room3d.to_parent(eyes))
        if self.parent.values:
            v = self.parent.values[-1]
            self.now = {"surprise": v["surprise"], "curiosity": v["progress"], "boredom": v["drive"]}
