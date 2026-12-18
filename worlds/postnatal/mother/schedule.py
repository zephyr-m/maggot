"""Расписание сцен сессии: что Опарыш «видит», пока мать говорит.

Сессия — ряд эпизодов. В эпизоде одно-два понятия из 22 слов и событие с ними.
Понятия тянутся из перетасованной колоды, поэтому за сессию все 22 встречаются почти
поровну. Картинку понятия по его имени рисует канал картинки после рождения (ZEP-22);
здесь только что, когда и с чем происходит. Сиды — dev, запечатанные 2001–2010 нельзя.
"""

from dataclasses import asdict, dataclass

import numpy as np

from prereg.sealed import CONFIRM_SEEDS
from worlds.postnatal.mother.words import WORDS

EVENTS = ("появляется", "катится", "падает", "прячется", "выглядывает", "лежит", "едет", "прыгает")


@dataclass(frozen=True)
class Episode:
    i: int
    t0: float  # секунды от начала записи
    t1: float
    concepts: tuple
    event: str

    def caption(self):
        """Подпись для матери: что сейчас на сцене."""
        return f"{' и '.join(self.concepts)}: {self.event}"


def make(seed, minutes, min_s=6.0, max_s=12.0, two_share=0.3):
    """Эпизоды на `minutes` минут, длина эпизода случайна в [min_s, max_s] секунд."""
    if seed in CONFIRM_SEEDS:
        raise ValueError(f"сид {seed} запечатан для подтверждения (prereg/sealed.py)")
    rng = np.random.default_rng(seed)
    deck, out, t, end = [], [], 0.0, minutes * 60.0

    def draw():
        if not deck:
            deck.extend(rng.permutation(len(WORDS)).tolist())
        return WORDS[deck.pop()]

    while t < end:
        dur = min(float(rng.uniform(min_s, max_s)), end - t)
        first = draw()
        pair = (first, draw()) if rng.random() < two_share else (first,)
        if len(set(pair)) < len(pair):
            pair = (first,)
        out.append(Episode(len(out), round(t, 3), round(t + dur, 3), pair, str(rng.choice(EVENTS))))
        t += dur
    return out


def at(episodes, t):
    """Эпизод, идущий в момент t, или None вне сессии."""
    for ep in episodes:
        if ep.t0 <= t < ep.t1:
            return ep
    return None


def to_json(episodes):
    return [asdict(ep) for ep in episodes]


def from_json(rows):
    return [Episode(r["i"], r["t0"], r["t1"], tuple(r["concepts"]), r["event"]) for r in rows]
