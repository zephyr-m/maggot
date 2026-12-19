"""Сознание (ZEP-17, питч почкования, PR 4): ведёт всегда, до рождения — фокус и рабочую память.

Почка метакогниции (heads/bud.py) на месте 3. Арбитража нет (решение 6 питча): лидер
фиксирован. До рождения выбора действий нет, поэтому «вести» значит решать, что идёт в фокус
рабочей памяти (§14, §17); телом сознание не управляет.

Как решает (содержание не зашиваем, §10): поверх потенциала внимания (Salience) — его допуск
идёт в фокус с той же силой. Своё у сознания:
  * пометка «больно»: событие гнезда сознания в журнале спинного мозга (FELT, t0+2 после
    рефлекса, §15) встаёт в фокус сильнее любого кадра; запустить рефлекс сознание не может;
  * быстрый слой (§6, темп 1): учится на ходу, днём, что достойно фокуса (допуск внимания
    на этом кадре), — своя задача, от неё почка расходится с метакогницией (веха 1.5).
"""

import math

import numpy as np

PAIN = "больно"  # пометка сознания в фокусе
INSIGHT = "озарение"  # наяву подсознание перекричало мир (ZEP-90)

# Голос подсознания (ZEP-90, третий критерий ZEP-68): громко во сне, тихо наяву. Ворота сна по
# ацетилхолину (Hasselmo 1999): наяву канал изнутри приглушён, ведёт мир; во сне — наоборот, а мир
# глушат сенсорные ворота таламуса (Steriade). Подсознание зовёт в фокус своим «правило не сбудется».
GAIN_AWAKE = 0.1  # усиление канала подсознания наяву
GAIN_ASLEEP = 1.0  # и во сне
SENSE_ASLEEP = 0.1  # доля силы мира во сне


def voice(hint, potential, asleep):
    """Вес подсознания в фокусе: доля его силы (усиление × hint) среди сил, что зовут в фокус."""
    w = (GAIN_ASLEEP if asleep else GAIN_AWAKE) * hint
    return w / (w + potential * (SENSE_ASLEEP if asleep else 1.0) + 1e-12)


class Consciousness:
    """Место 3 после почкования: bud — почка метакогниции (heads.bud.Bud)."""

    def __init__(self, bud, lr=1.0):
        self.bud, self.lr = bud, lr

    def __call__(self, x):
        """В моменте говорит: (p «кадр достоин фокуса», скрытый слой h)."""
        return self.bud(x)

    def lead(self, x, signals):
        """После оценки кадра: учит быстрый слой и решает фокус: {"focus": (что, сила) или None}."""
        z = (np.asarray(x, float) - self.bud.mu) / self.bud.sd
        lr = self.lr / (1 + z @ z)  # нормированный шаг (NLMS): один кадр не раскачивает почку
        self.bud.learn([x], [float(signals["admit"])], steps=1, lr=lr)
        if signals["felt"]["consciousness"]:
            return {"focus": (PAIN, math.inf)}
        if signals["admit"]:
            return {"focus": (signals["region"], signals["potential"])}
        hint = signals.get("hint")  # наяву подсознание тихо: в фокус, только если перекричало мир
        if hint is not None and voice(hint, signals["potential"], asleep=False) > 0.5:
            return {"focus": (INSIGHT, GAIN_AWAKE * hint)}
        return {"focus": None}


# ---------- После рождения: «это сделал я» (ZEP-86, питч «первые месяцы», Г3) ----------
# Сознание ведёт и ножку: вспышку лепета начинает с вероятностью BASE, а когда свой толчок
# предсказывает, что увидят глаза, — чаще (оценка контингентности, Watson 1972, 1979). Награды нет.
HISTORY = 12  # кадров своей команды, по которым ждём движение (эфферентная копия, как в утробе)
LR_SELF = 0.2  # шаг NLMS ожидания «мир ответил»
EMA_SELF = 0.02  # сглаживание ошибок: ~50 кадров (2,5 с)
BASE = 0.08  # вероятность начать вспышку лепета на кадре покоя
GAIN = 4.0  # во сколько раз чаще при полной контингентности (сверх 1)


class Agency:
    """Чувство «это сделал я»: насколько своя команда объясняет то, что видят глаза.

    Ожидание движения мира по последним HISTORY командам (NLMS) против ожидания без команд
    (только уровень, тот же шаг). contingency = 1 − ошибка с командами / без, ≥ 0: доля движения,
    которую объясняет своя ножка. Спаренный мобиль качается не от ножки — доля ≈ 0."""

    def __init__(self):
        self.w, self.level = np.zeros(HISTORY + 1), 0.0
        self.h = np.zeros(HISTORY)
        self.err_self = self.err_level = 1e-6
        self.contingency = 0.0

    def start(self, rng):
        """Начать ли вспышку лепета на этом кадре покоя."""
        return bool(rng.random() < BASE * (1 + GAIN * self.contingency))

    def see(self, kicked, motion):
        """Кадр: была ли своя команда-толчок (копия) и движение, которое увидели глаза."""
        self.h = np.r_[float(kicked), self.h[:-1]]
        z = np.r_[self.h, 1.0]
        e = motion - z @ self.w
        self.w += LR_SELF * e * z / (z @ z + 1e-6)
        e0 = motion - self.level
        self.level += LR_SELF * e0
        self.err_self += EMA_SELF * (e * e - self.err_self)
        self.err_level += EMA_SELF * (e0 * e0 - self.err_level)
        self.contingency = max(0.0, 1.0 - self.err_self / max(self.err_level, 1e-12))
