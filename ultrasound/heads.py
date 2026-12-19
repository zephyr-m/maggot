"""УЗИ «три головы» (ZEP-71): как головы расходятся ночь за ночью после почкования.

Срез только читает головы. После каждой ночи почкования (runs/experiments/budding.py,
крючок scan) берётся снимок почек; на одних и тех же кадрах отложенной утробы:
  * CKA скрытых слоёв каждой пары голов (метакогниция — тождественная вставка, heads.bud.deeper);
  * AUC подсознания (правило не сбудется) и сознания (кадр достоин фокуса) на своих задачах.
  * голос подсознания (ZEP-90): его вес в фокусе сознания за прошедший день наяву и во сне.
Ночь 0 — сразу после почкования: головы — копии, CKA ≈ 1, дня ещё не было (голос — NaN).
Гипотезы питча: Г5 (сна хватает, чтобы подсознание научилось), Г9 (расходятся прунингом).
"""

from itertools import combinations

import numpy as np

from heads.bud import deeper
from milestones.metrics import auc, linear_cka

HEADS = ("meta", "subconscious", "consciousness")


def night(meta, places, data):
    """Срез одной ночи: places — снимок мест 2 и 3, data — ((X, допуск), (X, правило не сбылось))."""
    (Xa, ya), (Xr, yr) = data
    buds = dict(
        zip(HEADS, (deeper(meta), places["subconscious"].bud, places["consciousness"].bud), strict=True)
    )
    out = {
        f"cka_{a}_{b}": linear_cka(buds[a].hidden(Xa), buds[b].hidden(Xa)) for a, b in combinations(HEADS, 2)
    }
    out["auc_subconscious"] = auc([buds["subconscious"](x)[0] for x in Xr], yr)
    out["auc_consciousness"] = auc([buds["consciousness"](x)[0] for x in Xa], ya)
    heard = places["subconscious"].voice
    for k in ("awake", "asleep"):
        out[f"voice_{k}"] = heard[-1][k] if heard else np.nan
    return {k: float(v) for k, v in out.items()}


def nights(meta, snaps, data):
    """Срезы всех ночей одного сида: {метрика: [ночь 0, ночь 1, …]}."""
    rows = [night(meta, s, data) for s in snaps]
    return {k: [r[k] for r in rows] for k in rows[0]}


def summary(per_seed):
    """По сидам: {метрика: [[сид 1 по ночам], [сид 2 …], …]}."""
    return {k: [s[k] for s in per_seed] for k in per_seed[0]}


def panel(ax, heads, keys, title, ylabel, colors):
    """Кривая по ночам: среднее по сидам и разброс."""
    for k, col in zip(keys, colors, strict=True):
        v = np.array(heads[k])
        n = np.arange(v.shape[1])
        ax.fill_between(n, v.min(0), v.max(0), color=col, alpha=0.2, linewidth=0)
        ax.plot(n, v.mean(0), color=col, lw=2, marker="o", ms=4, label=k.split("_", 1)[1])
    ax.set_title(title, loc="left")
    ax.set_xlabel("ночь после почкования")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=7, frameon=False)
