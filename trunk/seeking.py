"""Базовая ценность: влечение SEEKING (ZEP-23, спека §10, §13).

Закладывается только базовое влечение искать (SEEKING, Panksepp 1998), без «высших
ценностей»: те растут вместе с личностью и сюда не зашиваются (§10, механизм, а не
содержание). Внешней награды в утробе нет (`task="none"`), поэтому ценность внутренняя
и считается только из ошибки ожидания ствола.

Сигналы на каждый кадр (ошибка нормирована на τ — медиану ошибки ствола в утробе):
  * удивление: e/τ, ошибка предсказания как в ICM (Pathak et al. 2017,
    https://arxiv.org/abs/1705.05363). Новизна ценна, пока ситуация новая:
    вклад удивления гаснет как 1/n с числом встреч региона (count-based bonus);
  * прогресс обучения (Oudeyer, Kaplan & Hafner 2007): насколько ошибка в регионе упала
    между старой и новой половиной окна. Неучимый шум («шумный телевизор») даёт
    большое удивление, но нулевой прогресс, и перестаёт быть интересным;
  * ценность = прогресс + удивление/n;
  * влечение (drive): скука. Растёт к 1, когда ценность долго около нуля
    (всё привычно), и падает, когда интересное нашлось.

Регион — ситуация, в которой меряется прогресс. Пока его задаёт вызывающий
(клип, источник); потом его даст выбор игры (ZEP-28).

Выбора действия до рождения нет (§5): здесь ценность только считается и отдаётся
наверх. Метакогниция её видит, потенциал внимания (ZEP-28) и диалог после рождения
будут ею пользоваться: interest() называет самый интересный регион.
"""
from collections import defaultdict, deque

import numpy as np


class Seeking:
    def __init__(self, tau, window=16, boredom=0.9, scale=0.1):
        """tau — медиана ошибки ствола в утробе; window — окно прогресса (кадров);
        boredom — затухание средней ценности для влечения; scale — ценность, при которой
        влечение падает в e раз."""
        self.tau, self.window, self.boredom, self.scale = float(tau), window, boredom, scale
        self.reset()

    def reset(self):
        self.errs = defaultdict(lambda: deque(maxlen=self.window))
        self.visits = defaultdict(int)
        self.lp = defaultdict(float)
        self.mean_value = 0.0

    def progress(self, region):
        """Прогресс обучения региона: старая половина окна − новая, в единицах τ, ≥ 0,
        за вычетом стандартной ошибки разницы (иначе шум даёт ложный прогресс)."""
        e = np.asarray(self.errs[region])
        if len(e) < 4:
            return 0.0
        h = len(e) // 2
        old, new = e[:h], e[-h:]
        se = np.sqrt((old.var() + new.var()) / h)          # шум не выдаётся за прогресс
        return max(0.0, float(old.mean() - new.mean() - se))

    def observe(self, err, region=0):
        """Учесть ошибку ствола на кадре. Возвращает сигналы ценности этого кадра."""
        s = float(err) / self.tau
        self.visits[region] += 1
        self.errs[region].append(s)
        lp = self.lp[region] = self.progress(region)
        value = lp + s / self.visits[region]
        self.mean_value = self.boredom * self.mean_value + (1 - self.boredom) * value
        return {"surprise": s, "progress": lp, "value": value, "drive": self.drive}

    @property
    def drive(self):
        """Влечение SEEKING ∈ (0, 1]: 1 — всё привычно, скучно, хочется нового."""
        return float(np.exp(-self.mean_value / self.scale))

    def interest(self):
        """Регион с наибольшим прогрессом обучения (None, если регионов нет)."""
        return max(self.lp, key=self.lp.get) if self.lp else None


def womb_tau(trunk, clips):
    """τ — медиана ошибки ожидания ствола на клипах (без обучения)."""
    was, trunk.learning = trunk.learning, False
    try:
        errs = []
        for c in clips:
            trunk.reset()
            errs += [trunk.step(f) for f in c][1:]
        return float(np.median(errs))
    finally:
        trunk.learning = was
        trunk.reset()
