"""Подсознание (ZEP-17, питч почкования, PR 3): медленный свой, учится только во сне.

Почка метакогниции (heads/bud.py) получает свою задачу: по тому, что метакогниция видит
перед кадром, предсказать, что правило, которое ждало этот кадр, не сбудется («возможно, я
ошиблась», RuleBook.check). Днём оно молчит и только копит пачку дня; ночью учится на ней
и находит, на ком сидит ошибка: на отдельных правилах или на авторе целиком (§6, пример
питча: 7 правил из 10 не сбылось — виноват автор).

Мембрана односторонняя (§5, гипотеза Г2 питча): выводы видны наверх только для чтения
(membrane), переписать их снаружи нельзя. Подсознание советует, а вес автора меняет сон
правил (RuleBook.sleep): «советует», а не «правит само».
"""

from collections import defaultdict
from types import MappingProxyType

import numpy as np

SUSPECT = 0.5  # подсознание подозревает автора, если ждёт, что его правила чаще не сбудутся
WHOLE = 2  # «виноват автор целиком»: ошибки разошлись по стольким и более его правилам


class Subconscious:
    """Место 2 после почкования: bud — почка метакогниции (heads.bud.Bud)."""

    def __init__(self, bud):
        self.bud, self.day, self._seen = bud, [], {}

    def __call__(self, x):
        """В моменте молчит: (None, скрытый слой h)."""
        return None, self.bud.hidden(x)

    def observe(self, x, author, rule, failed):
        """Днём: кадр с правилом в пачку дня. Веса не трогает."""
        self.day.append((np.asarray(x, float), author, rule, bool(failed)))

    def sleep(self):
        """Ночью: учится на пачке дня, пишет выводы на мембрану, пачку забывает."""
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
