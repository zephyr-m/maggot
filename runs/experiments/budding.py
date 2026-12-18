"""Веха 1.5 (ZEP-17, питч почкования, PR 5): три головы после почкования разные, а не копии.

Родительская метакогниция при рождении (38 нед) уже застыла на 36 нед (parent.gestation.BUD_WEEK),
поэтому почкуемся прямо от неё. Дальше головы живут дни на настроечной утробе (такт с правилами):
сознание учится на ходу (что достойно фокуса), подсознание копит пачку дня и учится ночью
(правило не сбудется). Метакогниция не учится.

Соперник (гипотеза Г6 питча, prereg/DEVIATIONS.md): копии с тем же шумом на той же родительской
метакогниции, без своих задач. Их счёт на задачах голов — copy_scores, их CKA — контроль
(ожидаем ≈ 1, то есть 1.5 у копий провален).

Все замеры — на отложенной утробе, на одних и тех же кадрах:
  * CKA по скрытым слоям трёх голов (у метакогниции — тождественная вставка, heads.bud.deeper);
  * счёт на своей задаче — AUC: сознание — допуск внимания, подсознание — правило не сбылось;
  * первая голова — AUC и ECE метакогниции (как в 1.4) до и после дней почкования.
"""

import copy
from itertools import combinations

import numpy as np

from heads.bud import bud, deeper
from heads.meta import ConfidenceHead, collect
from heads.nest import Nest
from milestones import thresholds as T
from milestones.metrics import auc, ece, linear_cka
from milestones.stage1 import m1_5_budding as m15
from parent.gestation import heldout_womb
from parent.mind import Cycle, rules
from parent.seeking import Seeking

BOOK_CLIPS = 5  # клипов настроечной утробы на хранилище правил (как в tests/heads/test_bud.py)
NIGHTS = 5  # дней почкования: настроечная утроба делится на столько дней, после каждого — ночь
REGION = "утроба"


class _Witness:
    """Порт голов, который записывает, что видели головы и что было правдой (для счёта задач)."""

    def __init__(self, nest):
        self.nest, self.admit, self.rule = nest, [], []

    def before(self, parent, command, errs):
        return self.nest.before(parent, command, errs)

    def after(self, signals):
        x = self.nest.x.copy()
        self.admit.append((x, float(signals["admit"])))
        if signals.get("rule") is not None:
            self.rule.append((x, float(signals["rule_hits"] == 0)))
        return self.nest.after(signals)


def _first_head(meta, parent, clips):
    """AUC и ECE метакогниции на отложенных клипах (входы вехи 1.4)."""
    X, E, _ = collect(parent, clips, meta.value)
    p, good = meta.prob(X), (meta.tau > E).astype(float)
    return {"auc": auc(p, good), "ece": ece(p, good, T.CAL_BINS)}


def _scores(nest, data):
    """AUC каждой почки на своей задаче: сознание — допуск, подсознание — правило не сбылось."""
    sub, con = nest.places["subconscious"].bud, nest.places["consciousness"].bud
    (Xa, ya), (Xr, yr) = data
    return [auc([sub(x)[0] for x in Xr], yr), auc([con(x)[0] for x in Xa], ya)]


def budding(parent, seed, scan=None):
    """Веха 1.5 на одном сиде: parent — родительская метакогниция при рождении.
    scan(meta, снимки мест по ночам, данные) — крючок УЗИ «три головы» (ZEP-71), числа 1.5 не меняет."""
    parent = copy.deepcopy(parent)
    fit, test = heldout_womb(seed)
    parent.seeking = Seeking(parent.tau(fit))
    meta = ConfidenceHead().fit(parent, fit)
    book = rules.calibrate(parent, fit[:BOOK_CLIPS])
    for c in fit[:BOOK_CLIPS]:
        rules.experience(book, parent, c, REGION)
    nest = bud(Nest(parent, meta), parent, seed=seed)
    twin = copy.deepcopy(nest)  # копии с тем же шумом, без своих задач
    first_before = _first_head(meta, parent, test)
    days = np.array_split(np.arange(BOOK_CLIPS, len(fit)), NIGHTS)
    snaps = [copy.deepcopy(nest.places)] if scan else None
    with parent.frozen():
        for day in days:
            cycle = Cycle(parent, nest, book=book)
            for i in day:
                cycle.live(fit[i], region=REGION)
            nest.sleep()
            if scan:
                snaps.append(copy.deepcopy(nest.places))
        twin.places["consciousness"].lr = 0.0  # копия на отложенной утробе не учится
        witness = _Witness(twin)
        cycle = Cycle(parent, witness, book=book)
        for c in test:
            cycle.live(c, region=REGION)
    data = [tuple(map(np.array, zip(*pairs, strict=True))) for pairs in (witness.admit, witness.rule)]
    X = data[0][0]
    if scan:
        scan(meta, snaps, data)
    heads = [deeper(meta), nest.places["subconscious"].bud, nest.places["consciousness"].bud]
    first_after = _first_head(meta, parent, test)
    res = m15.check(
        [h.hidden(X) for h in heads],
        _scores(nest, data),
        _scores(twin, data),
        first_before,
        first_after,
        {"auc": True, "ece": False},
    )
    copies = [h.hidden(X) for h in (deeper(meta), *(p.bud for p in twin.places.values()))]
    res.metrics["copies_max_cka"] = max(linear_cka(a, b) for a, b in combinations(copies, 2))  # контроль
    return res
