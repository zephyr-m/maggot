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
        self.skills = {}  # навыки сознания по именам (words, voice, vision, scene) — в нём, не рядом (ZEP-140)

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


# ---------- После рождения: тянуться (ZEP-101, питч world3d шаг 5, Г4) ----------
# Готовое: лепет к цели (goal babbling, Rolf, Steil & Gienger 2010) — младенец тянется к тому,
# на что смотрит, и каждый взмах учит «куда идёт моя рука от такой команды»: обратная модель
# команда = W·[цель, 1] по парам (где оказалась рука, какая была команда), рекурсивные наименьшие
# квадраты с забыванием (RLS). Шум движений с возрастом меньше (созревание; von Hofsten 1991:
# путь руки к 4–5 мес из многих кусков становится одним). Награды нет: учит само «это сделала я-рука».
REACH_NOISE = 0.4  # шум команды взмаха в день рождения, рад (лепет)
REACH_MATURE = 0.8  # во сколько раз шум меньше с каждым днём
REACH_FORGET = 0.98  # забывание RLS: старые пары весят меньше
# 2.7′ (ZEP-111): с забыванием и тихим лепетом ковариация RLS раскачивается (covariance windup —
# известная болезнь RLS при бедном возбуждении): след P растёт ×7 за 8 дней, модель прыгает, хват
# падает. Готовое лечение — без забывания (λ = 1): что рука выучила, то помнит.
REACH_FORGET_PRIME = 1.0


class Reach:
    """Обратная модель руки: к какой команде суставов приводит взмах в точку goal (м)."""

    def __init__(self, joints, prior=10.0, forget=REACH_FORGET):
        self.W = np.zeros((joints, 4))
        self.P = np.eye(4) * prior
        self.forget = forget

    def aim(self, goal, rng, day):
        """Команда взмаха к цели: по модели плюс лепет, который с днями тише."""
        noise = REACH_NOISE * REACH_MATURE**day
        return self.W @ np.r_[goal, 1.0] + rng.normal(0.0, noise, len(self.W))

    def learn(self, hand, command):
        """Пара «рука оказалась в hand (м) от команды command» — шаг RLS."""
        z = np.r_[hand, 1.0]
        pz = self.P @ z
        k = pz / (self.forget + z @ pz)
        self.W += np.outer(command - self.W @ z, k)
        self.P = (self.P - np.outer(k, pz)) / self.forget


# Повтор голоса (ZEP-102, веха 2.8, Г3 «а»): как в DIVA (Guenther), карта «поза → звук» из своего
# лепета, повтор — по карте, потом подстройка на слух. Опора: лепет с 6 мес, подражание гласным с
# 3–5 мес (Kuhl & Meltzoff 1996). Судья — своё ухо; награда — голос мамы сразу после повтора
# (ZEP-127): лепет детей становится похож на речь от такого отклика (Goldstein, King & West 2003).
VOICE_STEP = 0.1  # доля размаха параметра на одну пробу подстройки
VOICE_KEEP = 2000  # проб в карте «поза → звук»: дальше — резервуарная выборка (ZEP-139)


class Voice:
    """Навык сознания «повторить за мамой»: память лепета и повтор с подстройкой на слух."""

    def __init__(self):
        self.poses, self.heard = [], []
        self.best = {}  # слово → позы последнего повтора (живой режим, ZEP-125): следующий начинается с них
        self.praised = {}  # слово → позы повтора, на который мама откликнулась (ZEP-127)
        self.seen, self.rng = 0, np.random.default_rng(0)  # карта не пухнет: резервуар (ZEP-139)

    def praise(self, word, poses):
        """Мама откликнулась сразу после повтора word: эта попытка — опора следующих."""
        self.praised[word] = np.array(poses)

    def babbled(self, poses, heard):
        """Лепет: сказал poses, услышал heard (части × полосы). Карта полна (VOICE_KEEP) — проба
        заменяет случайную старую (Vitter 1985, алгоритм R): вся жизнь представлена поровну."""
        self.seen += 1
        if len(self.poses) < VOICE_KEEP:
            self.poses.append(poses)
            self.heard.append(heard)
        elif (j := self.rng.integers(self.seen)) < VOICE_KEEP:
            self.poses[j], self.heard[j] = poses, heard

    def recall(self, target):
        """Первая попытка: для каждой части (слога) слова — поза из лепета, которая звучала ближе всего
        к ней в любом месте слова (слогов в словах разное число, ZEP-130)."""
        poses, heard = np.concatenate(self.poses), np.concatenate(self.heard)
        return poses[[np.argmin(((heard - t) ** 2).sum(1)) for t in target]]

    def repeat(self, target, hear, nudge, rng, tries, start=None, praised=None):
        """Повтор: по памяти, потом tries проб рядом; оставляет пробу, если на слух она ближе к маме.

        hear(poses) → что услышал; nudge(poses, rng, step) → позы рядом; start — прошлый повтор этого
        слова: если на слух он ближе, чем память лепета, подстройка продолжается с него (обратная связь
        от раза к разу, как в DIVA). praised — повтор, на который мама откликнулась: с него, даже если
        на слух он дальше (ZEP-127). Возвращает (позы, услышанное, расстояние первой попытки)."""
        poses = self.recall(target)
        heard = hear(poses)
        n = len(target)  # прошлый повтор — опора, только если слогов столько же
        praised, start = (p if p is not None and len(p) == n else None for p in (praised, start))
        if praised is not None:
            poses, heard = praised, hear(praised)
        elif start is not None:
            again = hear(start)
            if distance(again, target) < distance(heard, target):
                poses, heard = start, again
        first = distance(heard, target)
        for _ in range(tries):
            other = nudge(poses, rng, VOICE_STEP)
            sound = hear(other)
            if distance(sound, target) < distance(heard, target):
                poses, heard = other, sound
        return poses, heard, first


def distance(a, b):
    """Насколько звучание a не похоже на b: среднеквадратичная разница формы спектра. Слогов разное
    число — оба растянуты по времени до большего (линейно, нормировка длительности)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(len(a), len(b))
    a, b = _stretch(a, n), _stretch(b, n)
    return float(np.sqrt(((a - b) ** 2).mean()))


def _stretch(x, n):
    """Части × полосы → n частей по времени (линейная интерполяция)."""
    if len(x) == n:
        return x
    t = np.linspace(0.0, 1.0, n)
    s = np.linspace(0.0, 1.0, len(x))
    return np.stack([np.interp(t, s, x[:, k]) for k in range(x.shape[1])], 1)
