"""УЗИ утробы (ZEP-26): как ствол растёт от зачатия (нед 0) до рождения (нед 38).

Три отложенных сида 1001–1003, срезы на неделях trunk.gestation.CALENDAR.
    python experiments/ultrasound.py           # ~2 мин на CPU
→ results/ultrasound.json, results/ultrasound.png
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from milestones.mental_age import GESTATION
from trunk.gestation import BIRTH, CALENDAR, gestate
from ultrasound.scan import picture, scan, scan_sets
from worlds import womb

SEEDS = (1001, 1002, 1003)
SHOW = (0, 12, 24, 38)  # недели на картинке
OUT = os.path.join(os.path.dirname(__file__), "..", "results")

BG, INK, INK2 = "#191919", "#efefef", "#9c9c9c"
SERIES = ("#338ced", "#e76624", "#00a888", "#d28e05")  # тёмная тема, слоты 1–4
SOURCES = ("среда Womb-v0", "события", "дрейф", "волны")


def run(seeds=SEEDS, weeks=CALENDAR, n_per_class=60):
    res, pics = {}, {}
    for seed in seeds:
        sets = scan_sets(seed, n_per_class)
        for w, t in gestate(seed, womb.womb_clips(seed), weeks):
            r = scan(t, sets)
            print(f"seed {seed} нед {w:2d}: {r}")
            res.setdefault(w, []).append(r)
            if seed == seeds[0] and w in SHOW:
                pics[w] = picture(t, sets)
    return res, pics


def summary(res):
    out = {}
    for w, rs in sorted(res.items()):
        row = {k: [r["probes"][k] for r in rs] for k in rs[0]["probes"]}
        row["pred_err"] = [r["pred_err"] for r in rs]
        row["surprise"] = [r["surprise"] for r in rs]
        row["drive"] = [r["seeking"]["drive"] for r in rs]  # влечение SEEKING (ZEP-36)
        row["value"] = [r["seeking"]["value"] for r in rs]
        out[str(w)] = row
    return out


def _fan(ax, img):
    """Мозаика атомов в «веере» УЗИ-датчика."""
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w]
    cx, r = w / 2, np.hypot(xx - w / 2, yy + h * 0.15)
    ang = np.degrees(np.arctan2(xx - cx, yy + h * 0.15))
    mask = (np.abs(ang) < 38) & (r > h * 0.2) & (r < h * 1.12)
    ax.imshow(np.where(mask, img, np.nan), cmap="gray", interpolation="nearest")
    ax.set_facecolor("black")
    ax.set_xticks([])
    ax.set_yticks([])


def mosaic(atoms):
    a = atoms[:64]
    a = (a - a.min((1, 2), keepdims=True)) / (np.ptp(a, axis=(1, 2), keepdims=True) + 1e-8)
    tiles = np.pad(a, ((0, 0), (1, 1), (1, 1))).reshape(8, 8, 18, 18)
    return tiles.transpose(0, 2, 1, 3).reshape(144, 144)


def pca2(X):
    X = X - X.mean(0)
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    return X @ vt[:2].T


def plot(summ, pics, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "text.color": INK,
            "axes.labelcolor": INK2,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "axes.edgecolor": "#444444",
            "font.size": 9,
        }
    )
    fig = plt.figure(figsize=(13, 10), facecolor=BG)
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.1], hspace=0.35, wspace=0.25)
    for i, w in enumerate(SHOW):
        ax = fig.add_subplot(gs[0, i])
        _fan(ax, mosaic(pics[w]["atoms"]))
        ax.set_title(f"{w} нед" + (" · рождение" if w == BIRTH else ""), color=INK)
        ax2 = fig.add_subplot(gs[1, i], facecolor=BG)
        P, y = pca2(pics[w]["states"]), pics[w]["labels"]
        for c, mk in zip(range(4), "osD^", strict=False):
            ax2.scatter(
                *P[y == c].T, s=18, color=SERIES[c], marker=mk, edgecolor=BG, linewidth=0.6, label=SOURCES[c]
            )
        ax2.set_xticks([])
        ax2.set_yticks([])
        if i == 0:
            ax2.set_ylabel("состояния «что», PCA")
            ax.set_ylabel("словарь ствола W", color=INK2)
    fig.axes[1].legend(loc="lower left", fontsize=7, frameon=False, bbox_to_anchor=(0, -0.02))
    weeks = np.array([int(w) for w in summ])
    marks = [(s.months, "/".join(s.milestones)) for s in GESTATION if s.milestones]

    def line_panel(ax, keys, title, ylabel, colors):
        for k, col in zip(keys, colors, strict=False):
            v = np.array([summ[str(w)][k] for w in weeks])
            ax.fill_between(weeks, v.min(1), v.max(1), color=col, alpha=0.2, linewidth=0)
            ax.plot(weeks, v.mean(1), color=col, lw=2, marker="o", ms=4)
            if len(keys) > 1:
                ax.annotate(
                    k,
                    (weeks[-1], v.mean(1)[-1]),
                    xytext=(4, 0),
                    textcoords="offset points",
                    color=INK,
                    va="center",
                    fontsize=8,
                )
        for m, _lab in marks:
            ax.axvline(m, color="#444444", lw=0.8, ls="--")
        ax.set_facecolor(BG)
        ax.set_title(title, color=INK, loc="left")
        ax.set_xlabel("недели от зачатия")
        ax.set_ylabel(ylabel)
        ax.set_xlim(-1, BIRTH + (7 if len(keys) > 1 else 1))
        ax.grid(axis="y", color="#333333", lw=0.5)

    probes = [k for k in summ["0"] if k not in ("pred_err", "surprise", "drive", "value")]
    line_panel(
        fig.add_subplot(gs[2, :2]),
        probes,
        "Зонды: что читается из ствола (шанс 0,25)",
        "точность",
        SERIES[:3],
    )
    line_panel(fig.add_subplot(gs[2, 2]), ["pred_err"], "Ошибка ожидания кадра ↓", "MSE", [SERIES[0]])
    line_panel(
        fig.add_subplot(gs[2, 3]),
        ["surprise"],
        "Удивление невозможному ↑",
        "ошибка невозм. / возм.",
        [SERIES[1]],
    )
    fig.text(
        0.01,
        0.985,
        "УЗИ Опарыша: ствол от зачатия до рождения · сиды 1001–1003 · "
        "пунктир = вехи срока (24 1.1, 27 1.2, 30 1.3, 32 сон, 34 1.4, 36 1.5)",
        color=INK2,
        fontsize=9,
        va="top",
    )
    fig.savefig(path, dpi=110, facecolor=BG, bbox_inches="tight")
    plt.close(fig)


def main():
    res, pics = run()
    summ = summary(res)
    with open(os.path.join(OUT, "ultrasound.json"), "w") as f:
        json.dump(summ, f, ensure_ascii=False, indent=1)
    plot(summ, pics, os.path.join(OUT, "ultrasound.png"))
    return summ


if __name__ == "__main__":
    main()
