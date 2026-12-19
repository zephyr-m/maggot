"""Отчёт УЗИ: сводка срезов по неделям и картинка (ZEP-26).

Зовётся из прогона runs (эксперимент ultrasound, ZEP-38): python -m runs.run runs/ultrasound.json
"""

import matplotlib
import numpy as np

matplotlib.use("Agg")  # картинка в файл, без экрана
import matplotlib.pyplot as plt

from milestones.mental_age import GESTATION
from milestones.thresholds import VOICE_AWAKE_MAX
from parent.gestation import BIRTH
from ultrasound import heads

SHOW = (0, 12, 24, 38)  # недели на картинке
BG, INK, INK2 = "#191919", "#efefef", "#9c9c9c"
SERIES = ("#338ced", "#e76624", "#00a888", "#d28e05")  # тёмная тема, слоты 1–4
LABELS = ("среда Womb-v0", "события", "дрейф", "волны")  # источники утробы на картинке


MIND = ("habituation", "dishabituation", "span", "hold", "hold_possible", "heart_skill")  # ZEP-45
REFLEX = ("foreign", "reflex_order", "reflex", "hurt", "lat_hurt", "lat_consciousness_nest")  # ZEP-44, ZEP-56


def signals(r):
    """Числа одного среза строкой: зонды, ожидание, удивление, SEEKING, зонды ума.
    Одна строка и для сводки, и для журнала прогона."""
    return {
        **r["probes"],
        "pred_err": r["pred_err"],
        "surprise": r["surprise"],
        "drive": r["seeking"]["drive"],  # влечение SEEKING (ZEP-36)
        "value": r["seeking"]["value"],
        **r["curiosity"],
        **r["memory"],
        "heart_skill": r["heart"]["skill"],
        "foreign": r["reflex"]["foreign"],
        "reflex_order": r["reflex"]["order"],
        "reflex": r["reflex"]["reflex"],
        "hurt": r["reflex"]["hurt"],
        "lat_hurt": r["reflex"]["lat_hurt"],  # тактов рефлекс → «больно» (ZEP-56)
        "lat_consciousness_nest": r["reflex"]["lat_consciousness_nest"],  # рефлекс → гнездо сознания в spine/
    }


def summary(res):
    out = {}
    for w, rs in sorted(res.items()):
        rows = [signals(r) for r in rs]
        out[str(w)] = {k: [row[k] for row in rows] for k in rows[0]}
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


def plot(summ, pics, path, three=None):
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
    fig = plt.figure(figsize=(13, 20.5), facecolor=BG)
    gs = fig.add_gridspec(6, 4, height_ratios=[1, 1, 1.1, 1.1, 1.1, 1.1], hspace=0.4, wspace=0.25)
    for i, w in enumerate(SHOW):
        ax = fig.add_subplot(gs[0, i])
        _fan(ax, mosaic(pics[w]["atoms"]))
        ax.set_title(f"{w} нед" + (" · рождение" if w == BIRTH else ""), color=INK)
        ax2 = fig.add_subplot(gs[1, i], facecolor=BG)
        P, y = pca2(pics[w]["states"]), pics[w]["labels"]
        for c, mk in zip(range(4), "osD^", strict=True):
            ax2.scatter(
                *P[y == c].T, s=18, color=SERIES[c], marker=mk, edgecolor=BG, linewidth=0.6, label=LABELS[c]
            )
        ax2.set_xticks([])
        ax2.set_yticks([])
        if i == 0:
            ax2.set_ylabel("состояния «что», PCA")
            ax.set_ylabel("словарь родительской метакогниции W", color=INK2)
    fig.axes[1].legend(loc="lower left", fontsize=7, frameon=False, bbox_to_anchor=(0, -0.02))
    weeks = np.array([int(w) for w in summ])
    marks = [(s.months, "/".join(s.milestones)) for s in GESTATION if s.milestones]

    def line_panel(ax, keys, title, ylabel, colors):
        for k, col in zip(keys, colors, strict=True):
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

    probes = [k for k in summ["0"] if k not in ("pred_err", "surprise", "drive", "value", *MIND, *REFLEX)]
    line_panel(
        fig.add_subplot(gs[2, :2]),
        probes,
        "Зонды: что читается из родительской метакогниции (шанс 0,25)",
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
    line_panel(
        fig.add_subplot(gs[3, :2]),
        ["habituation", "dishabituation"],
        "Любопытство SEEKING: привыкание ↓, к новому ↑",
        "отношение ценностей",
        SERIES[:2],
    )
    line_panel(
        fig.add_subplot(gs[3, 2]),
        ["hold", "hold_possible"],
        "Рабочая память: удержание",
        "тактов без входа",
        SERIES[1:3],
    )
    line_panel(
        fig.add_subplot(gs[3, 3]),
        ["heart_skill"],
        "Ожидание удара сердца ↑",
        "1 − MSE / MSE «как сейчас»",
        [SERIES[3]],
    )
    heart = np.array([summ[str(w)]["heart_skill"] for w in weeks]).mean(1)
    ax = fig.axes[-1]
    ax.set_ylim(-0.3, max(0.3, heart.max() + 0.05))  # неделя 0 далеко внизу: подпись вместо оси
    ax.annotate(f"нед 0: {heart[0]:.1f}", (weeks[0], -0.28), color=INK2, fontsize=8)
    ax = fig.axes[-2]
    span = np.mean(summ[str(BIRTH)]["span"])
    ax.text(0.02, 0.5, f"объём {span:.1f} слота из 3", transform=ax.transAxes, color=INK2, fontsize=8)
    line_panel(
        fig.add_subplot(gs[4, :2]),
        ["foreign"],
        "Спинной мозг: толчок для родительской метакогниции «не я» ↑",
        "log10 ошибки ощущений: толчок / своё",
        [SERIES[0]],
    )
    line_panel(
        fig.add_subplot(gs[4, 2]),
        ["reflex_order"],
        "Рефлекс < «больно» < сознание",
        "доля толчков",
        [SERIES[2]],
    )
    fig.axes[-1].set_ylim(-0.05, 1.05)
    line_panel(
        fig.add_subplot(gs[4, 3]),
        ["lat_hurt", "lat_consciousness_nest"],
        "Рефлекс → «больно» → сознание",
        "тактов после рефлекса",
        SERIES[1:3],
    )
    fig.axes[-1].set_ylim(0, 3)
    if three:  # три головы по ночам почкования (ZEP-71)
        ax = fig.add_subplot(gs[5, :2], facecolor=BG)
        cka = [k for k in three if k.startswith("cka_")]
        heads.panel(ax, three, cka, "Три головы: сходство CKA по ночам ↓", "CKA", SERIES[:3])
        ax.axhline(0.7, color="#444444", lw=0.8, ls="--")  # порог вехи 1.5
        ax = fig.add_subplot(gs[5, 2], facecolor=BG)
        aucs = ["auc_subconscious", "auc_consciousness"]
        heads.panel(ax, three, aucs, "Головы на своих задачах ↑", "AUC", SERIES[1:3])
        ax = fig.add_subplot(gs[5, 3], facecolor=BG)  # голос подсознания (ZEP-90)
        heads.panel(ax, three, ["voice_awake", "voice_asleep"], "Подсознание в фокусе", "вес", SERIES[1:3])
        ax.axhline(VOICE_AWAKE_MAX, color="#444444", lw=0.8, ls="--")
    fig.text(
        0.01,
        0.985,
        "УЗИ Опарыша: родительская метакогниция от зачатия до рождения · сиды 1001–1003 · "
        "пунктир = вехи срока (24 1.1, 27 1.2, 30 1.3, 32 сон, 34 1.4, 36 1.5); нижний ряд — ночи после почкования",
        color=INK2,
        fontsize=9,
        va="top",
    )
    fig.savefig(path, dpi=110, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
