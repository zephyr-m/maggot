"""Базовая ценность: влечение SEEKING (ZEP-23, спека §10, §13).

Закладывается только базовое влечение искать (SEEKING, Panksepp 1998), без «высших
ценностей»: те растут вместе с личностью и сюда не зашиваются (§10, механизм, а не
содержание). Внешней награды в утробе нет (`task="none"`), поэтому ценность внутренняя
и считается только из ошибки ожидания родительской метакогниции.

Сигналы на каждый кадр (ошибка нормирована на τ — медиану ошибки родительской метакогниции в утробе):
  * удивление: e/τ, ошибка предсказания как в ICM (Pathak et al. 2017,
    https://arxiv.org/abs/1705.05363). Новизна ценна, пока ситуация новая:
    вклад удивления гаснет как 1/n с числом встреч региона (count-based bonus);
  * прогресс обучения (Oudeyer, Kaplan & Hafner 2007): насколько ошибка в регионе упала
    между старой и новой половиной окна. Неучимый шум («шумный телевизор») даёт
    большое удивление, но нулевой прогресс, и перестаёт быть интересным;
  * ценность = прогресс + удивление/n;
  * влечение (drive): скука. Растёт к 1, когда ценность долго около нуля
    (всё привычно), и падает, когда интересное нашлось;
  * валентность (valence, ZEP-44): «больно» от спинного мозга (spine/reflex.py, Appraisal),
    ≤ 0. Ценность кадра = ценность SEEKING + валентность: больно — значит хуже (Panksepp:
    боль — отрицательный аффект). Влечение и прогресс считаются только из SEEKING: боль
    не делает регион скучнее или интереснее.

Родительская метакогниция считает SEEKING сам на каждом кадре с полным контекстом (Parent.step, ZEP-36):
влечение заводится при рождении (parent.gestation.born) с τ родительской метакогниции, сигналы кадра копятся
в parent.values. Регион — источник утробы (worlds.prenatal.womb.SOURCES, clip.source); его может дать
выбор игры (GameChoice, parent/mind/salience.py, ZEP-28).

Выбора действия до рождения нет (§5): здесь ценность только считается и отдаётся
наверх. Метакогниция её видит, потенциал внимания (ZEP-28) и сознание после рождения
будут ею пользоваться: interest() называет самый интересный регион.
"""

from collections import defaultdict, deque
from functools import partial

import numpy as np

from worlds.prenatal.womb import body_of, felt_of, source_of

SIGNALS = ("surprise", "progress", "value", "drive", "valence")  # что SEEKING отдаёт наверх на каждый кадр


class Seeking:
    def __init__(self, tau, window=16, boredom=0.9, scale=0.1):
        """tau — τ родительской метакогниции (Parent.tau) на отложенной утробе; window — окно прогресса (кадров);
        boredom — затухание средней ценности для влечения; scale — ценность, при которой
        влечение падает в e раз."""
        self.tau, self.window, self.boredom, self.scale = float(tau), window, boredom, scale
        self.reset()

    def reset(self):
        self.errs = defaultdict(
            partial(deque, maxlen=self.window)
        )  # partial, не lambda: родительская метакогниция сохраняется в чекпоинт
        self.visits = defaultdict(int)
        self.lp = defaultdict(float)
        self.mean_value = 0.0

    def progress(self, region):
        """Прогресс обучения региона: старая половина окна − новая, в единицах τ, ≥ 0,
        за вычетом двух стандартных ошибок разницы (односторонний порог ~2.3 %): с одной
        ошибкой шумный телевизор давал ложный прогресс на каждом шестом кадре и уводил
        цель рабочей памяти (ZEP-27)."""
        e = np.asarray(self.errs[region])
        if len(e) < 4:
            return 0.0
        h = len(e) // 2
        old, new = e[:h], e[-h:]
        se = np.sqrt((old.var() + new.var()) / h)  # шум не выдаётся за прогресс
        return max(0.0, float(old.mean() - new.mean() - 2 * se))

    def observe(self, err, region=0, valence=0.0):
        """Учесть ошибку родительской метакогниции на кадре и валентность «больно». Возвращает сигналы кадра."""
        s = float(err) / self.tau
        self.visits[region] += 1
        self.errs[region].append(s)
        lp = self.lp[region] = self.progress(region)
        value = lp + s / self.visits[region]  # ценность SEEKING
        self.mean_value = self.boredom * self.mean_value + (1 - self.boredom) * value
        v = float(valence)
        return {"surprise": s, "progress": lp, "value": value + v, "drive": self.drive, "valence": v}

    @property
    def drive(self):
        """Влечение SEEKING ∈ (0, 1]: 1 — всё привычно, скучно, хочется нового."""
        return float(np.exp(-self.mean_value / self.scale))

    def interest(self):
        """Регион с наибольшим прогрессом обучения (None, если регионов нет)."""
        return max(self.lp, key=self.lp.get) if self.lp else None


def signals(values):
    """Сигналы последнего кадра вектором (SIGNALS); нули, если ценности ещё нет."""
    return np.array([values[-1][k] for k in SIGNALS]) if values else np.zeros(len(SIGNALS))


def look(parent, clips, tau=None):
    """Пройти клипы глазами родительской метакогниции; средние сигналы SEEKING по кадрам. Родительская метакогниция не меняется:
    влечение живёт через все клипы, а после взгляда возвращается каким было.

    tau: если дана, смотреть свежим влечением с этой τ (срез УЗИ, до рождения влечения нет),
    иначе — влечением самой родительской метакогниции."""
    own = parent.seeking
    if tau is not None:
        parent.seeking = Seeking(tau)
    try:
        vals = []
        with parent.frozen():
            for c in clips:
                parent.reset()
                parent.region = source_of(c)
                for x in zip(c, body_of(c), felt_of(c), strict=True):
                    parent.step(*x)
                vals += parent.values
        return {k: float(np.mean([v[k] for v in vals])) if vals else 0.0 for k in SIGNALS}
    finally:
        parent.seeking = own
