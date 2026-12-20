"""Места под три головы (ZEP-63, питч почкования, веха 1.0).

На 4 нед на родительской метакогниции закладываются три места, как нервная трубка даёт
три первичных мозговых пузыря (spec/mental_age.md). Место 1 — метакогниция (heads/meta.py),
она уже учится. Места 2 и 3 — подсознание и сознание: у них есть скрытый слой на тех же
признаках, что видит метакогниция, но выход заглушён нулями. Они есть, молчат и основу
не меняют: в родительскую метакогницию никто из них не пишет.

Почкование (Net2Net, 36 нед, heads/bud.py) заполнит места копиями метакогниции.
Головы входят в такт через порт (parent/mind/cycle.py): «до кадра» (before) и «после кадра»
(after, исход правил для подсознания); ночью — sleep (подсознание учится на пачке дня).
"""

import numpy as np

from heads.meta import features

NEST_WEEK = 4  # то же, что milestones.thresholds.NEST_WEEK: место закладки по сроку
PLACES = ("subconscious", "consciousness")  # места 2 и 3; место 1 — метакогниция


class Place:
    """Место головы: скрытый слой на признаках метакогниции, выход — нули, пока не отпочкуется."""

    def __init__(self, hidden=16, seed=0):
        self.hidden, self.rng = hidden, np.random.default_rng(seed)
        self.W1 = None  # заводится по размеру признаков при первом взгляде
        self.w2 = np.zeros(hidden)

    def __call__(self, x):
        """(выход, скрытый слой h) на признаках x."""
        if self.W1 is None:
            self.W1 = self.rng.normal(0, 1 / np.sqrt(len(x)), (len(x), self.hidden))
        h = np.tanh(x @ self.W1)
        return float(h @ self.w2), h


class Nest:
    """Три места на родительской метакогниции; meta — первая голова (ConfidenceHead) или None."""

    def __init__(self, parent, meta=None, hidden=16, seed=0):
        if parent.week < NEST_WEEK:
            raise ValueError(f"мест под головы до {NEST_WEEK} нед ещё нет (неделя {parent.week})")
        self.meta = meta
        self.places = {name: Place(hidden, seed * 10 + i) for i, name in enumerate(PLACES)}

    @classmethod
    def of(cls, meta, subconscious, consciousness):
        """Порт из трёх голов, что уже выросли (живая жизнь, ZEP-141): тот же такт, что в утробе."""
        nest = cls.__new__(cls)
        nest.meta, nest.places = meta, {"subconscious": subconscious, "consciousness": consciousness}
        return nest

    def before(self, parent, command, errs):
        """Порт такта «до кадра»: p метакогниции и выходы мест 2 и 3."""
        x = self.x = features(parent, command, errs, True if self.meta is None else self.meta.value)
        p = None if self.meta is None else float(self.meta.prob(x[None])[0])
        return {"confidence": p, "places": {name: place(x)[0] for name, place in self.places.items()}}

    def after(self, signals):
        """Порт такта «после кадра»: правило, которое ждало кадр, сбылось или нет — в пачку дня
        подсознания; сознание решает фокус. Отдаёт решение сознания или None: сознания ещё нет,
        фокус решает потенциал внимания."""
        rule = signals.get("rule")
        sub, lead = self.places["subconscious"], self.places["consciousness"]
        if rule is not None and hasattr(sub, "observe"):
            sub.observe(self.x, rule["author"], rule["index"], signals["rule_hits"] == 0)
        if hasattr(sub, "hint"):  # голос подсознания (ZEP-90): сознание слышит его тихо
            signals = {**signals, "hint": sub.hint(self.x)}
            sub.hear(signals["hint"], signals["potential"])
        return lead.lead(self.x, signals) if hasattr(lead, "lead") else None

    def sleep(self):
        """Ночь: подсознание учится на пачке дня. Выводы — мембрана, только для чтения."""
        sub = self.places["subconscious"]
        return sub.sleep() if hasattr(sub, "sleep") else None
