"""Подсознание (ZEP-17, питч почкования, PR 3): медленный свой, учится только во сне.

Почка метакогниции (heads/bud.py) получает свою задачу: по тому, что метакогниция видит
перед кадром, предсказать, что правило, которое ждало этот кадр, не сбудется («возможно, я
ошиблась», RuleBook.check). Днём оно молчит и только копит пачку дня; ночью учится на ней
и находит, на ком сидит ошибка: на отдельных правилах или на авторе целиком (§6, пример
питча: 7 правил из 10 не сбылось — виноват автор).

Мембрана односторонняя (§5, гипотеза Г2 питча): выводы видны наверх только для чтения
(membrane), переписать их снаружи нельзя. Подсознание советует, а вес автора меняет сон
правил (RuleBook.sleep): «советует», а не «правит само».

Голос (ZEP-90): hint — «правило не сбудется» на кадре; сознание слышит его тихо наяву и громко
во сне (heads.consciousness.voice). Ночью подсознание проигрывает кадры дня и пишет в voice,
каким был его вес в фокусе днём и во сне.
"""

from collections import defaultdict
from types import MappingProxyType

import numpy as np

from heads.consciousness import voice

SUSPECT = 0.5  # подсознание подозревает автора, если ждёт, что его правила чаще не сбудутся
WHOLE = 2  # «виноват автор целиком»: ошибки разошлись по стольким и более его правилам


class Subconscious:
    """Место 2 после почкования: bud — почка метакогниции (heads.bud.Bud)."""

    def __init__(self, bud):
        self.bud, self.day, self._seen = bud, [], {}
        self.skills = {}  # навыки подсознания (longing, sleep, dreamer) — в нём, не рядом (ZEP-140)
        self.heard, self.voice = [], []  # (hint, потенциал) кадров дня; по ночам {"awake", "asleep"}

    def __call__(self, x):
        """В моменте молчит: (None, скрытый слой h)."""
        return None, self.bud.hidden(x)

    def hint(self, x):
        """«Правило не сбудется» на кадре — то, чем подсознание зовёт в фокус."""
        return float(_probs(self.bud, np.asarray(x, float)[None])[0])

    def hear(self, hint, potential):
        """Днём: что подсознание сказало и как громко звал мир."""
        self.heard.append((hint, potential))

    def observe(self, x, author, rule, failed):
        """Днём: кадр с правилом в пачку дня. Веса не трогает."""
        self.day.append((np.asarray(x, float), author, rule, bool(failed)))

    def sleep(self):
        """Ночью: голос дня наяву и во сне, учится на пачке дня, пишет выводы на мембрану, пачку забывает."""
        if self.heard:
            h, pot = np.array(self.heard).T
            self.voice.append({k: float(np.mean(voice(h, pot, k == "asleep"))) for k in ("awake", "asleep")})
        self.heard = []
        if self.day:
            X = np.array([d[0] for d in self.day])
            y = np.array([d[3] for d in self.day], float)
            self.bud.learn(X, y)
            p = _probs(self.bud, X)
            by = defaultdict(list)
            for (_, author, rule, failed), q in zip(self.day, p, strict=True):
                by[author].append((rule, failed, q))
            self._seen = {a: _verdict(v) for a, v in by.items()}
        self.day = []
        return self.membrane

    @property
    def membrane(self):
        """Выводы наверх, только для чтения: {автор: {"fail": ждёт неудач, "suspect", "whole"}}."""
        return MappingProxyType({a: MappingProxyType(v) for a, v in self._seen.items()})


def _probs(bud, X):
    H = bud.hidden(X)
    return 1 / (1 + np.exp(-(H @ bud.w + bud.b)))


def _verdict(events):
    """Вывод об авторе: какую долю неудач подсознание ждёт и на ком ошибка."""
    fail = float(np.mean([q for _, _, q in events]))
    bad_rules = {r for r, failed, _ in events if failed}
    return {"fail": fail, "suspect": fail > SUSPECT, "whole": fail > SUSPECT and len(bad_rules) >= WHOLE}


# ---------- Тяга к маме (ZEP-115, решение Zephyr 20.12: «Да, в подсознании») ----------
# Система CARE/PANIC (Panksepp 1998; оттуда же SEEKING в parent/seeking.py): разлука с мамой —
# медленно растущая тоска, её голос и объятие успокаивают. Сильно соскучился — зовёт её своим
# голосом, как разлучённый малыш (separation call; решение Zephyr 20.12 «Зовёт тебя своим голосом»).
# Спокойный учит слова полным шагом, тоскующий — хуже (гипотеза: тревога мешает учёбе, а надёжная
# привязанность — опора, Bowlby). Медленное чувство живёт в подсознании, голов по-прежнему три.
MISS_TAU = 120.0  # с без мамы, за которые тоска вырастает на 1 − 1/e
VOICE_TAU = 20.0  # с её голоса, за которые тоска спадает в e раз
HUG_TAU = 5.0  # с объятия, за которые тоска спадает в e раз
CALL = 0.7  # тоска, с которой он зовёт маму
CALL_EVERY = 15.0  # с между зовами


class Longing:
    """Тоска по маме в [0, 1]: step(dt, голос, объятие) раз в такт; calls() — пора ли звать."""

    def __init__(self, level=0.0):
        self.level, self.quiet = level, CALL_EVERY  # quiet: с с последнего зова
        self.held = False  # мама обнимает сейчас (в живом режиме — Maggot выделен кликом)

    def step(self, dt, voice, hug):
        """Такт dt с: объятие и голос успокаивают (объятие сильнее), без них тоска растёт."""
        if hug or voice:
            self.level *= np.exp(-dt / (HUG_TAU if hug else VOICE_TAU))
        else:
            self.level += (1.0 - self.level) * (1.0 - np.exp(-dt / MISS_TAU))
        self.quiet += dt
        return self.level

    def calls(self):
        """Сильно соскучился и давно не звал — зовёт сейчас."""
        if self.level < CALL or self.quiet < CALL_EVERY:
            return False
        self.quiet = 0.0
        return True

    def steps(self, full):
        """Сколько шагов учёбы на слово: full у спокойного, 1 у тоскующего (линейно)."""
        return max(1, round(full - (full - 1) * self.level))


# ---------- Давление сна (ZEP-134, Zephyr 20.12: «сам решает, когда спать») ----------
# Готовое — двухпроцессная модель Борбели (Borbély 1982; Daan, Beersma & Borbély 1984): процесс S
# в бодрствовании растёт к 1 экспонентой, засыпает у верхнего порога, сон сбрасывает к нижнему. У
# младенца S копится быстрее, бодрствование между снами короче (Jenni & LeBourgeois 2006) и
# растёт с возрастом: сколько часов в сутки он не спит и сколько раз спит днём — нормы Iglowstein
# et al. 2003 и Galland et al. 2012 (AWAKE_H, NAPS). Скорость — ещё от нагрузки дня: новое и
# удивительное грузит синапсы, сон их разгружает (гипотеза синаптического гомеостаза, Tononi &
# Cirelli 2006); после учёбы медленные волны сна сильнее до ~25 % (Huber et al. 2004) — LOAD_GAIN.
# Скука (влечение SEEKING ≈ 1) — нового нет, нагрузка мала. Пока плачет и зовёт маму, не уснёт.
UPPER, LOWER = 0.7, 0.3  # пороги S: засыпает у верхнего, просыпается у нижнего (гипотеза: симметрично)
LOAD_GAIN = 0.25  # на столько быстрее копится S в день сплошь нового (Huber et al. 2004: +25 % SWA)
AWAKE_H = ((0, 9.4), (6, 9.8), (12, 10.1), (24, 11.0))  # ч бодрствования в сутки по месяцам жизни
NAPS = ((0, 4.0), (3, 3.5), (6, 2.5), (9, 2.0), (12, 1.8), (18, 1.0), (24, 1.0))  # дневных снов в сутки


def _by_age(table, months):
    m, v = np.array(table).T
    return float(np.interp(months, m, v))


def awake_hours(months):
    """Часов в сутки без сна в этом возрасте (24 − сон: Galland 2012 для 0–2 мес, дальше Iglowstein 2003)."""
    return _by_age(AWAKE_H, months)


def wake_window(months):
    """Часов бодрствования между снами: сутки без сна поровну на промежутки между дневными снами."""
    return awake_hours(months) / (_by_age(NAPS, months) + 1.0)


class Sleep:
    """Давление сна S ∈ [0, 1]: step(часы, нагрузка, возраст) наяву; sleepy() — пора спать; nap() — поспал."""

    def __init__(self, level=LOWER):
        self.level, self.asleep, self.naps = level, False, 0

    def step(self, hours, load, months):
        """Бодрствовал hours ч с нагрузкой load ∈ [0, 1] (0 — скучно, 1 — всё новое) в months мес.
        Без нагрузки S доходит от нижнего порога до верхнего ровно за окно бодрствования возраста."""
        tau = wake_window(months) / np.log((1 - LOWER) / (1 - UPPER))
        rate = (1.0 + LOAD_GAIN * float(np.clip(load, 0.0, 1.0))) / tau
        self.level += (1.0 - self.level) * (1.0 - np.exp(-hours * rate))
        return self.level

    def sleepy(self, calling=False):
        """Пора спать: давление у верхнего порога и не плачет по маме."""
        return self.level >= UPPER and not calling

    def nap(self):
        """Поспал: давление сброшено к нижнему порогу (сон разгрузил синапсы), проснулся."""
        self.level, self.naps = LOWER, self.naps + 1


# ---------- Сны 3D-комнаты (решение Zephyr 20.12: «Подсознание учит образ дня, снит из него») ----------
# Днём подсознание копит то, что видят оба глаза (стереокадр 2 × 64 × 64 RGB), ночью учит его сжатый
# образ — главные оси (PCA, готовое: sklearn) — и снит из него: сон — смесь двух пережитых кадров в
# образе (сон перемешивает пережитое в новое, Stickgold 2005; Wamsley 2014), развёрнутая обратно в
# пиксели двумя глазами. Размыто, как сон: образ помнит главное, не всё.
DREAM_AXES = 32  # осей образа дня
LIFE_POINTS = 2048  # точек образа на всю жизнь (резервуар), живой режим (ZEP-139)


class Dreamer:
    """Сны комнаты: see(глаза) днём, night() учит образ, dream(n) — сны (n, 2, 64, 64, 3) uint8."""

    def __init__(self, axes=DREAM_AXES):
        self.axes, self.day, self.shape, self.pca, self.Z = axes, [], None, None, None
        self.seen, self.rng = 0, np.random.default_rng(0)  # точки образа всей жизни (grow)

    def see(self, eyes):
        """Стереокадр дня: (2, 64, 64, 3) uint8."""
        self.shape = np.shape(eyes)
        self.day.append(np.asarray(eyes, np.float32).reshape(-1) / 255.0)

    def night(self):
        """Учит образ дня (PCA) и помнит, где в нём каждый пережитый кадр."""
        from sklearn.decomposition import PCA  # noqa: PLC0415 — нужна только ночью

        X = np.array(self.day)
        self.pca = PCA(min(self.axes, len(X) - 1), random_state=0).fit(X)
        self.Z = self.pca.transform(X)
        return self

    def grow(self):
        """Ночь живой жизни (ZEP-139, Г4 питча целостности): образ не заменяется днём, а дообучается
        (IncrementalPCA.partial_fit, sklearn); точки образа — резервуарная выборка всей жизни (Vitter 1985,
        алгоритм R), так во сне мешаются старое и новое (Stickgold 2005). Прежний образ (PCA одного дня)
        входит в новый своими кадрами. День короче осей образа — копится до следующей ночи. Отдаёт,
        выучил ли."""
        from sklearn.decomposition import IncrementalPCA  # noqa: PLC0415 — нужна только ночью

        X = np.array(self.day)
        if not isinstance(self.pca, IncrementalPCA):  # первая ночь жизни или образ прежнего вида
            old = self.pca.inverse_transform(self.Z) if self.pca is not None else X[:0]
            X = np.vstack([old, X]) if len(X) else old
            self.pca, self.Z, self.seen = IncrementalPCA(self.axes), None, 0
        if len(X) < self.axes:
            return False
        self.pca.partial_fit(X)
        Z = list(self.Z) if self.Z is not None else []
        for z in self.pca.transform(X):
            self.seen += 1
            if len(Z) < LIFE_POINTS:
                Z.append(z)
            elif (j := self.rng.integers(self.seen)) < LIFE_POINTS:
                Z[j] = z
        self.Z, self.day = np.array(Z), []
        return True

    def dream(self, n, rng, shuffle=False):
        """n снов: смесь двух кадров дня в образе. shuffle — контроль: каждая ось образа взята
        у своего случайного кадра (величины те же, связи между осями разорваны)."""
        i, j = rng.integers(len(self.Z), size=(2, n))
        a = rng.random((n, 1))
        Z = a * self.Z[i] + (1 - a) * self.Z[j]
        if shuffle:
            Z = self.Z[rng.integers(len(self.Z), size=Z.shape), np.arange(Z.shape[1])]
        X = np.clip(self.pca.inverse_transform(Z), 0.0, 1.0)
        return (X * 255).astype(np.uint8).reshape(n, *self.shape)
