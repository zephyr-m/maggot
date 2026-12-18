"""Проверочные стимулы и линейные зонды (probing, Alain & Bengio 2016,
https://arxiv.org/abs/1610.01644) для УЗИ.

Зонд — гребневой линейный классификатор поверх замороженных состояний родительской метакогниции; точность —
повторная k-fold кросс-валидация (ridge_probe).
Он сам ничего не учит в родительской метакогниции: читает, что в состояниях уже есть.
Все стимулы свои (render16, Pymunk), сиды не пересекаются с утробой и вехами.
"""

import numpy as np

from worlds import scenes
from worlds.prenatal.waves import wave_clips
from worlds.prenatal.womb import drift_clips, womb_env_clips

K_OBS, K_IMAG = 3, 5  # видит 3 кадра, дальше «додумывает» 5
N_PHYSICS = 8  # клипов «физики» на n_per_class: 480 при 60 — рост правила виден над шумом зонда (ZEP-59)


def probe_sets(seed, n_per_class=60):
    """Наборы для зондов: {имя: (клипы, метки, число классов, вид признака)}.

    что         — какой источник утробы на входе (физика среды, события, дрейф, волны);
    физика      — какое правило Бейтсона (упругость × масса) у шара при любой внешности,
                  по удивлению родительской метакогниции (ZEP-32): зонд читает ошибку ожидания по кадрам, то есть
                  где родительская метакогниция не ждала того, что увидела. Клип целиком, как в 1.2 (50 кадров, темп
                  утробы): масса видна только по толчку шара-зонда в конце клипа. Знание
                  последствий меряем как у младенцев — по удивлению (Baillargeon 1995), а не
                  по тому, что родительская метакогниция видит: видит правило уже случайная родительская метакогниция (ZEP-32);
    предвидение — где будет пятно через 5 кадров, которых родительская метакогниция не видела: она видит 3 кадра
                  и дальше катит собственное ожидание (как сновидение); зонд читает
                  последнее состояние. Скорость в одном кадре не видна, её надо понять.
    """
    rng = np.random.default_rng(70_000 + seed)
    n = n_per_class
    src = [
        womb_env_clips(rng, n, length=8),
        scenes.voe_possible_clips(rng, n),
        drift_clips(rng, n, length=8),
        wave_clips(rng, n, n_frames=8),
    ]
    src_clips = [c[:8] for group in src for c in group]
    rules, rule_y, rrng = [], [], rng.spawn(1)[0]  # физика: свой генератор, остальные стимулы те же
    for i in range(N_PHYSICS * n):
        look = ((0.45, 0.03), (1.0, 0.09))[rrng.integers(2)]
        rules.append(scenes.bateson_clip(*scenes.BATESON_RULES[i % 4], *look, rrng))
        rule_y.append(i % 4)
    fut = [scenes.future_clip(rng, K_OBS + K_IMAG) for _ in range(4 * n)]
    xf = np.array([f[1] for f in fut])
    return {
        "что": (src_clips, np.repeat(np.arange(4), n), 4, "states"),
        "физика": (rules, np.array(rule_y), 4, "surprise"),
        "предвидение": (
            [f[0][:K_OBS] for f in fut],
            np.digitize(xf, np.quantile(xf, [0.25, 0.5, 0.75])),
            4,
            "rollout",
        ),
    }


def rollout(parent, clip, k_imag=K_IMAG):
    """Родительская метакогниция видит clip, потом k_imag шагов кормит себя своим же ожиданием кадра.
    Возвращает последнее состояние. Родительская метакогниция не учится."""
    with parent.frozen():
        for f in clip:
            parent.step(f)
        for _ in range(k_imag):
            parent.step(parent.predict()[0])
        return parent.rs[-1].copy()


def surprise(parent, clip):
    """Признак клипа для зонда «физика»: ошибка ожидания родительской метакогниции на каждом кадре (удивление).
    Родительская метакогниция не учится (Parent.errors смотрит через frozen)."""
    return parent.errors(clip)


def features(parent, clip):
    """Признак клипа для зонда: состояния обоих потоков (среднее и сдвиг конец − начало)."""
    T = len(clip)
    what = parent.embed(clip, stream="what").reshape(T, -1)
    where = parent.embed(clip, stream="where").reshape(T, -1)
    return np.concatenate([what.mean(0), what[-1] - what[0], where.mean(0), where[-1] - where[0]])


def ridge_probe(X, y, n_classes, alpha=10.0, folds=5, reps=4):
    """Точность гребневого зонда: повторная стратифицированная k-fold кросс-валидация
    (reps раз по folds частей), средняя точность на отложенных частях. Каждый клип хоть
    раз в проверке: на 60 отложенных одна ошибка — 1,7 п. п., и рост «физики» у сида
    тонул в шуме (ZEP-59)."""
    accs = []
    for r in range(reps):
        rng = np.random.default_rng(r)
        part = np.empty(len(y), int)
        for c in range(n_classes):  # стратификация: каждый класс поровну по частям
            idx = rng.permutation(np.flatnonzero(y == c))
            part[idx] = np.arange(len(idx)) % folds
        for f in range(folds):
            tr, te = part != f, part == f
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
            Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
            Y = np.eye(n_classes)[y[tr]]
            W = np.linalg.solve(Xtr.T @ Xtr + alpha * np.eye(X.shape[1]), Xtr.T @ (Y - Y.mean(0)))
            accs.append(np.mean((Xte @ W).argmax(1) == y[te]))
    return float(np.mean(accs))
