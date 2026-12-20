"""Слой рефлексов: спинной мозг Опарыша (ZEP-30, спека §15). Пакет ниже родительской метакогниции: worlds ← spine ← parent.

Нижний слой архитектуры поглощения (subsumption, Brooks 1986,
https://doi.org/10.1109/JRA.1986.1087032): короткая связка «стимул → ответ» в петле
тела, без головы. Слои выше рефлекс видят, но не запускают; рефлекс их не ждёт.

Стимул — толчок извне. Его выдаёт сверка эфферентной копии (EfferenceComparator,
worlds/prenatal/babbling.py): ощущение не совпало с тем, что тело само заказало.

Порядок ответов на один стимул фиксирован, как у человека при ожоге:
  1. рефлекс отдёргивания (spinal): тот же такт, ошибка сверки выше порога θ →
     команда «прочь от источника» подавляет команду сверху на hold тактов
     (suppression-узел Брукса);
  2. оценка «больно» (appraisal, подсознание и ценность): сигнал боли m/θ (ноцицептор
     молчит ниже порога θ, иначе своё движение копилось бы в боль) идёт вверх
     по линии задержки (восходящий путь, ≥1 такт) и копится в утечном интеграторе;
     «больно», когда накопленное ≥ 1. Валентность (−накопленное) — вход ценности (§13);
  3. реакция сознания (consciousness): слышит только событие «больно», через свою
     линию задержки (≥1 такт). Самой головы до рождения нет (§5): здесь её гнездо.

Каждый слой выше видит нижний только через линию задержки ≥ 1 такта, и ни один слой
ниже не читает верхний. Поэтому t(рефлекс) < t(больно) < t(сознание) — свойство
архитектуры, а не настройки. Содержание минимально (§10): один рефлекс и порог θ,
выученный на своём лепете (что тело делает само, то не стимул): рефлекс
ловит только сильное чужое (толчок, удар), лёгкое касание до него не доходит.

Хватательный рефлекс ладони (ZEP-101, решение Zephyr 20.12): второй рефлекс того же слоя.
Ладонь коснулась предмета → пальцы сжимаются сами, вместе (синергия), пока касание есть, и ещё
HOLD кадров; команда «сжать» сверху в это время подавлена. Так у новорождённого (palmar grasp,
Twitchell 1965; гаснет к 4–6 мес). Тянуться учится сознание (heads.consciousness.Reach), хват —
рефлекс: голова его видит, но не запускает.

Подключение (ZEP-44). Дуга — петля тела мира (порт в worlds/prenatal/babbling.py):
спинной мозг плода (fetal_arc) встаёт в тело в пути вынашивания (parent.gestation.womb_of),
и на каждом кадре отдаёт наверх вектор FELT — что почувствовал: сработал ли рефлекс,
«больно», событие гнезда сознания и валентность. Родительская метакогниция кладёт валентность в ценность
рядом с SEEKING, метакогниция видит журнал (рефлекс, «больно») прошлого кадра, такт —
всё вместе; УЗИ режет то же на неделях срока.
"""

from collections import deque

import numpy as np

from worlds.prenatal.babbling import N_ACTIONS, Body, EfferenceComparator, babble
from worlds.prenatal.womb import SKIP

STAY, LEFT, RIGHT = 0, 1, 2
FELT = ("reflex", "hurt", "consciousness", "valence")  # что дуга отдаёт наверх на каждом такте


class DelayLine:
    """Проводящий путь: что вошло на такте t, выходит на такте t + delay (до того — 0)."""

    def __init__(self, delay):
        self.line = deque([0.0] * delay)

    def __call__(self, x):
        self.line.append(x)
        return self.line.popleft()


class Spinal:
    """Рефлекс отдёргивания: ошибка сверки > θ → команда прочь от источника на hold тактов."""

    def __init__(self, comparator, theta, hold=3):
        self.comparator, self.theta, self.hold = comparator, float(theta), hold
        self.reset()

    def reset(self):
        self.prev = np.array([0.0, 0.0, 1.0], np.float32)
        self.left, self.out = 0, STAY

    def motor(self, command):
        """Команда сверху → команда в тело. Пока рефлекс держит, верхняя подавлена."""
        return self.out if self.left > 0 else command

    def sense(self, command, sensed):
        """Ощущение такта → (ошибка сверки m, сработал ли рефлекс на этом такте)."""
        c = np.eye(N_ACTIONS, dtype=np.float32)[[command, command]]
        s = np.vstack([self.prev, sensed]).astype(np.float32)
        m = float(self.comparator.mismatch(c, s)[1])
        dx = float(sensed[0] - self.comparator.predict(c, s)[1, 0])  # чужой сдвиг по x
        self.prev = np.asarray(sensed, np.float32)
        self.left = max(self.left - 1, 0)
        fired = m > self.theta and self.left == 0
        if fired:  # отдёрнуться: дальше в сторону толчка, прочь от того, что толкнуло
            self.out, self.left = (RIGHT if dx > 0 else LEFT), self.hold
        return m, fired


class Appraisal:
    """Оценка «больно»: утечный интегратор сигнала боли, пришедшего по восходящему пути."""

    def __init__(self, delay=1, leak=0.5):
        assert delay >= 1, "оценка видит рефлекторную дугу только с задержкой"
        self.delay, self.leak = delay, leak
        self.reset()

    def reset(self):
        self.path, self.acc, self.hurt = DelayLine(self.delay), 0.0, False

    def __call__(self, pain):
        """Сигнал боли такта (m/θ) → сработала ли оценка «больно» на этом такте."""
        self.acc = self.leak * self.acc + self.path(pain)
        fired = self.acc >= 1.0 and not self.hurt
        self.hurt = self.acc >= 1.0
        return fired

    @property
    def valence(self):
        """Валентность для ценности (§13): боль отрицательна, без боли — ровно 0."""
        return -self.acc if self.acc else 0.0


class Consciousness:
    """Гнездо сознания: слышит только событие «больно», через свою задержку."""

    def __init__(self, delay=1):
        assert delay >= 1, "сознание видит оценку только с задержкой"
        self.delay = delay
        self.reset()

    def reset(self):
        self.path = DelayLine(self.delay)

    def __call__(self, hurt):
        return bool(self.path(float(hurt)))


class ReflexArc:
    """Три слоя на одном стимуле. events — журнал тактов срабатывания по слоям:
    головы его читают (метакогниция видит рефлекс), но запустить рефлекс не могут."""

    LAYERS = ("reflex", "appraisal", "consciousness")

    def __init__(self, spinal, appraisal=None, consciousness=None):
        self.spinal = spinal
        self.appraisal = Appraisal() if appraisal is None else appraisal
        self.consciousness = Consciousness() if consciousness is None else consciousness
        self.reset()

    def reset(self):
        self.t = 0
        self.events = {k: [] for k in self.LAYERS}
        for layer in (self.spinal, self.appraisal, self.consciousness):
            layer.reset()

    def motor(self, command):
        return self.spinal.motor(command)

    def sense(self, command, sensed):
        """Один такт снизу вверх: рефлекс, затем оценка, затем сознание.
        Возвращает FELT такта: (рефлекс, «больно», сознание — 0/1; валентность ≤ 0)."""
        m, reflex = self.spinal.sense(command, sensed)
        pain = m / self.spinal.theta if m > self.spinal.theta else 0.0  # ноцицептор молчит ниже порога
        hurt = self.appraisal(pain)
        said = self.consciousness(hurt)
        for k, fired in zip(self.LAYERS, (reflex, hurt, said), strict=True):
            if fired:
                self.events[k].append(self.t)
        self.t += 1
        return np.array([reflex, hurt, said, self.appraisal.valence], np.float32)


def grow_spinal(seed, n=40, length=32, margin=2.0, hold=3, skip=1):
    """Спинной мозг сида: сверка, выученная на своём лепете без предметов, и порог
    θ = margin · наибольшая своя ошибка сверки (своё движение рефлекс не запускает).
    skip — шагов среды на шаг тела (в утробе родительской метакогниции SKIP)."""
    rng = np.random.default_rng(seed)
    eps = [babble(rng, length, n_objects=0, skip=skip) for _ in range(n)]
    c = np.concatenate([e["command"] for e in eps])
    s = np.concatenate([e["sensed"] for e in eps])
    comparator = EfferenceComparator().fit(c, s)
    theta = margin * float(comparator.mismatch(c, s).max())
    return Spinal(comparator, theta, hold)


def fetal_arc(seed):
    """Рефлекторная дуга плода сида: спинной мозг, выросший на своём лепете в теле утробы
    (шаг тела = кадр Womb-v0, SKIP). Петля тела для parent.gestation.womb_of."""
    return ReflexArc(grow_spinal(seed, skip=SKIP))


def live(arc, rng, actions, pushes=None, n_objects=0):
    """Прожить эпизод в теле: команды сверху (лепет) идут через рефлекторную дугу.
    pushes — {такт: импульс (ix, iy)}: толчки извне. Отдаёт команды, ушедшие в тело."""
    pushes = pushes or {}
    body = Body(rng, len(actions) + 1, n_objects)
    arc.reset()
    out = []
    for t, a in enumerate(actions):
        if t in pushes:
            body.push(pushes[t])
        c = arc.motor(int(a))
        sensed, _ = body.step(c)
        arc.sense(c, sensed)
        out.append(c)
    body.close()
    return np.array(out)


GRASP_HOLD = 10  # кадров (0,5 с) рефлекс держит хват после того, как касание пропало


class Grasp:
    """Хватательный рефлекс ладони: касание ладони → «сжать» до упора, команда сверху подавлена."""

    def __init__(self, close, hold=GRASP_HOLD):
        self.close, self.hold, self.left = close, hold, 0

    def __call__(self, touched, command):
        """Касание ладони на этом кадре и команда «сжать» сверху → команда в кисть."""
        self.left = self.hold if touched else max(self.left - 1, 0)
        return self.close if self.left else command

    @property
    def holding(self):
        """Держит ли рефлекс хват сейчас."""
        return self.left > 0
