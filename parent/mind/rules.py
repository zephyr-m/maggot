"""Правила с автором (ZEP-24, спека §3, §4, §9.1, §9.7): мост родительская метакогниция → запись.

Главный принцип организма: всё — правило с автором и условиями рождения, которое
проверяется опытом. Здесь это явный, читаемый и правимый объект, а не часть весов.

Запись Rule (§3): (ситуация, действие, исход, автор, игра, условия рождения).
Правило формулируется и вводится (RuleBook.write), а не учится градиентом.

Доверие Trust (§4): иерархия Бета «автор → игра → правило» (иерархический Байес:
мало улик внизу — опора на уровень выше). Сила априорного у автора задаёт, как
трудно его переубедить: физике верят почти безусловно (её вес падает только под
горой противоречий, §10), человеку — плавающе, сама модель — один автор из многих.
Нижний уровень (правило) всегда учится быстро: в v4 устаревший учитель был пойман
только доверием по правилу, а не по игре. Конфликт правил решает вес (§4).

Два темпа (§6): check — быстрый, ставит флаг «возможно, я ошиблась»;
sleep — медленный, пачкой: устаревшие правила на пересмотр, доверие авторам
пересчитывается, с проверкой «автор изменился».

Мост (experience): родительская метакогниция только смотрит клип (Parent.frozen, опыт — из worlds/).
Ситуация — нормированное [r_t, r_{t−1}], действие — копия команды лепета (None —
покой), исход — сдвиг r_{t+1} − r_t. Мир — автор «физика»: его исход пишется правилом, если
такого правила ещё нет. Ожидание самой родительской метакогниции — мнение автора «сам»: так модель
знает, где по каждой игре она уверена, а где гадает (§4, калибровка).
"""

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from parent.parent import CONTEXT
from worlds.prenatal.womb import N_CMD, body_of

PHYSICS, SELF = "физика", "сам"  # прочие авторы (мать, ZEP-33) — по имени
PRIORS = {PHYSICS: (0.99, 1000.0)}  # автор → (стартовый вес, сила априорного)
DEFAULT_PRIOR = (0.5, 4.0)  # человек, книга, другая модель, сама модель
RULE_STRENGTH = 4.0  # нижний уровень иерархии учится быстро
STALE_FLAGS, STALE_RATE = 3, 0.4  # правило на пересмотр: ≥3 флагов и >40% ошибок
CHANGED, MIN_BATCH = 0.3, 3  # «автор изменился»: пачка сна (≥3 улик) расходится с его весом сильнее
FORGET = 0.05  # сколько улик остаётся у пересмотренного правила / изменившегося автора


def unit(v):
    """Вектор единичной длины: ситуации сравниваются по направлению."""
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-8)


@dataclass(frozen=True)
class Birth:
    """Условия рождения правила (§9.1): когда, в какой игре, от кого, где."""

    t: int
    game: object
    author: str
    where: str = ""


@dataclass
class Rule:
    situation: np.ndarray  # нормированный ключ ситуации
    action: int | None  # None — покой, действия нет
    outcome: np.ndarray  # ожидаемый исход
    author: str
    birth: Birth
    flags: int = 0  # «возможно, я ошиблась» с последнего сна
    seen: int = 0  # проверок с последнего сна
    reviews: list = field(default_factory=list)  # (t, игра) — когда уходило на пересмотр


class Trust:
    """Доверие: счётчики Бета (сбылось, не сбылось) на (автор,), (автор, игра), (автор, игра, правило)."""

    def __init__(self, priors=None):
        self.priors = {**PRIORS, **(priors or {})}
        self.counts = defaultdict(lambda: [0.0, 0.0])

    def value(self, author, game=None, rule=None):
        m, k = self.priors.get(author, DEFAULT_PRIOR)
        for key in ((author,), (author, game), (author, game, rule)):
            if key[-1] is None:
                break
            ok, bad = self.counts[key]
            strength = RULE_STRENGTH if len(key) == 3 else k
            m = (ok + strength * m) / (ok + bad + strength)
        return float(m)

    def add(self, key, ok, n):
        c = self.counts[key]
        c[0] += ok
        c[1] += n - ok


class RuleBook:
    """Хранилище правил с авторами. tau — порог ошибки исхода, radius — радиус ситуации."""

    def __init__(self, tau, radius, priors=None, cap=2000):
        self.tau, self.radius, self.cap = float(tau), float(radius), cap
        self.rules, self.trust, self.log = [], Trust(priors), []

    # ---------- запись ----------
    def write(self, situation, action, outcome, author, game, t, where=""):
        """Ввести правило. Возвращает его номер (None — хранилище полно)."""
        if len(self.rules) >= self.cap:
            return None
        birth = Birth(t, game, author, where)
        self.rules.append(Rule(unit(situation), action, np.asarray(outcome, float), author, birth))
        return len(self.rules) - 1

    def find(self, situation, action, author=None):
        """Номера правил о той же ситуации и действии (author — только его правила)."""
        s = unit(situation)
        return [
            i
            for i, r in enumerate(self.rules)
            if r.action == action
            and (author is None or r.author == author)
            and np.linalg.norm(r.situation - s) < self.radius
        ]

    def weight(self, i, game):
        r = self.rules[i]
        return self.trust.value(r.author, game, i)

    # ---------- сознание: в моменте ----------
    def predict(self, situation, action, game):
        """Конфликт правил решает вес автора: (исход, вес, номер) или None."""
        found = self.find(situation, action)
        if not found:
            return None
        i = max(found, key=lambda j: self.weight(j, game))
        return self.rules[i].outcome, self.weight(i, game), i

    def check(self, situation, action, actual, game):
        """Быстрый темп: сверить правила с исходом, поставить флаги. Отдаёт число сбывшихся."""
        hits = 0
        for i in self.find(situation, action):
            r = self.rules[i]
            ok = self._ok(r.outcome, actual)
            r.seen += 1
            r.flags += not ok
            hits += ok
            self.log.append((r.author, game, i, ok))
        return hits

    def claim(self, author, predicted, actual, game):
        """Мнение автора без записи правила (например, ожидание родительской метакогниции): только доверие."""
        ok = self._ok(predicted, actual)
        self.log.append((author, game, None, ok))
        return ok

    def _ok(self, predicted, actual):
        d = np.asarray(predicted, float) - np.asarray(actual, float)
        return bool(np.mean(d**2) < self.tau)

    # ---------- подсознание: сон ----------
    def sleep(self, t, game):
        """Медленный темп. Отдаёт {'stale': правила на пересмотр, 'changed': изменившиеся авторы}."""
        stale = []
        for i, r in enumerate(self.rules):
            if r.flags >= STALE_FLAGS and r.flags / max(r.seen, 1) > STALE_RATE:
                r.reviews.append((t, game))
                for key in [k for k in self.trust.counts if len(k) == 3 and k[2] == i]:
                    self.trust.counts[key][0] *= FORGET
                stale.append(i)
            r.flags = r.seen = 0
        batch = defaultdict(list)
        for author, g, i, ok in self.log:
            batch[(author,)].append(ok)
            batch[(author, g)].append(ok)
            if i is not None:
                batch[(author, g, i)].append(ok)
        changed = []
        for key, oks in batch.items():
            c = self.trust.counts[key]
            m = (c[0] + 1) / (sum(c) + 2)
            if len(oks) >= MIN_BATCH and sum(c) > 0 and abs(np.mean(oks) - m) > CHANGED:
                c[0] *= FORGET
                c[1] *= FORGET
                changed.append(key)
            self.trust.add(key, sum(oks), len(oks))
        self.log = []
        return {"stale": stale, "changed": changed}


# ---------- мост: родительская метакогниция → запись ----------
def action_of(command):
    """Копия команды лепета → номер действия; None — покой (команды нет)."""
    c = np.asarray(command, float)
    return int(c.argmax()) if c.any() else None


def situation_of(parent):
    """Ситуация глазами родительской метакогниции: нормированное [r_t, r_{t−1}]."""
    return unit(np.concatenate([parent.rs[-1], parent.rs[-2]]))


def walk(parent, clip):
    """Пройти клип без обучения: (ситуация, действие, ожидание родительской метакогниции, исход).

    Исход — сдвиг состояния r_{t+1} − r_t (так правило переносится на соседние
    ситуации), ожидание родительской метакогниции — тот же сдвиг по её r̂_{t+1}."""
    body = body_of(clip)
    out = []
    with parent.frozen():
        for t, f in enumerate(clip):
            if t >= CONTEXT:
                r_t, pending = parent.rs[-1], glance(parent, body[t, :N_CMD])
            parent.step(f, body[t])
            if t >= CONTEXT:
                out.append((*pending, parent.rs[-1] - r_t))
    return out


def glance(parent, command):
    """До кадра (нужен полный контекст): (ситуация, действие, ожидаемый родительской метакогницией сдвиг r̂_{t+1} − r_t).
    Один путь для walk и для такта (parent/mind/cycle.py)."""
    r_hat, _ = parent.expectation(command)
    return situation_of(parent), action_of(command), r_hat - parent.rs[-1]


def meet(book, situation, action, r_hat, outcome, game, t):
    """Один шаг опыта: правила сверяются с миром, ожидание родительской метакогниции — мнение «сам»,
    новый исход мира пишется правилом автора «физика». Отдаёт число сбывшихся правил."""
    hits = book.check(situation, action, outcome, game)
    book.claim(SELF, r_hat, outcome, game)
    if not book.find(situation, action, PHYSICS):
        book.write(situation, action, outcome, PHYSICS, game, t, where="мир")
    return hits


def calibrate(parent, clips, priors=None, cap=2000):
    """Хранилище под родительскую метакогницию: tau — медиана ошибки ожидания родительской метакогниции в пространстве r,
    radius — медиана расстояния до ближайшей другой ситуации: на таком расстоянии
    сдвиг соседа ошибается меньше τ (проверено на утробе, сид 2001)."""
    steps = [s for c in clips for s in walk(parent, c)]
    tau = float(np.median([np.mean((r_hat - r) ** 2) for _, _, r_hat, r in steps]))
    S = np.array([s for s, *_ in steps])[:300]
    D = np.linalg.norm(S[:, None] - S[None], axis=2)
    np.fill_diagonal(D, np.inf)
    return RuleBook(tau, float(np.median(D.min(1))), priors, cap)


def experience(book, parent, clip, game, t0=0):
    """Прожить клип: правила сверяются с миром, ожидание родительской метакогниции — мнение «сам»,
    новый исход мира пишется правилом автора «физика». Отдаёт следующий t."""
    for k, step in enumerate(walk(parent, clip)):
        meet(book, *step, game, t0 + k)
    return t0 + len(clip)
