"""Проверочные стимулы и линейные зонды (probing, Alain & Bengio 2016,
https://arxiv.org/abs/1610.01644) для УЗИ.

Зонд — гребневой линейный классификатор поверх замороженных состояний ствола.
Он сам ничего не учит в стволе: читает, что в состояниях уже есть.
Все стимулы свои (render16, Pymunk), сиды не пересекаются с утробой и вехами.
"""

import numpy as np

from milestones import stimuli
from trunk.womb import drift_clips, womb_env_clips
from worlds.waves import wave_clips

K_OBS, K_IMAG = 3, 5  # видит 3 кадра, дальше «додумывает» 5


def future_clip(rng, n_frames=K_OBS + K_IMAG, noise=0.02):
    """Пятно плывёт влево или вправо с разной скоростью; возвращает (клип, x в последнем кадре)."""
    d = rng.choice([-1, 1])
    sp = rng.uniform(0.02, 0.06)
    x0, y = rng.uniform(0.25, 0.75), rng.uniform(0.2, 0.8)
    xs = x0 + d * sp * np.arange(n_frames)
    return stimuli._clip_from_tracks([(xs, np.full(n_frames, y), 0.07, 1.0)], rng, noise), xs[-1]


def probe_sets(seed, n_per_class=60):
    """Наборы для зондов: {имя: (клипы, метки, число классов, вид признака)}.

    что         — какой источник утробы на входе (физика среды, события, дрейф, волны);
    физика      — какое правило Бейтсона (упругость × масса) у шара при любой внешности;
    предвидение — где будет пятно через 5 кадров, которых ствол не видел: он видит 3 кадра
                  и дальше катит собственное ожидание (как сновидение); зонд читает
                  последнее состояние. Скорость в одном кадре не видна, её надо понять.
    """
    rng = np.random.default_rng(70_000 + seed)
    n = n_per_class
    src = [
        womb_env_clips(rng, n, length=8),
        stimuli.voe_possible_clips(rng, n),
        drift_clips(rng, n, length=8),
        wave_clips(rng, n, n_frames=8),
    ]
    src_clips = [c[:8] for group in src for c in group]
    rules, rule_y = [], []
    for i in range(2 * n):
        look = ((0.45, 0.03), (1.0, 0.09))[rng.integers(2)]
        rules.append(stimuli.bateson_clip(*stimuli.BATESON_RULES[i % 4], *look, rng, n_frames=30)[::3])
        rule_y.append(i % 4)
    fut = [future_clip(rng) for _ in range(4 * n)]
    xf = np.array([f[1] for f in fut])
    return {
        "что": (src_clips, np.repeat(np.arange(4), n), 4, "states"),
        "физика": (rules, np.array(rule_y), 4, "states"),
        "предвидение": (
            [f[0][:K_OBS] for f in fut],
            np.digitize(xf, np.quantile(xf, [0.25, 0.5, 0.75])),
            4,
            "rollout",
        ),
    }


def rollout(trunk, clip, k_imag=K_IMAG):
    """Ствол видит clip, потом k_imag шагов кормит себя своим же ожиданием кадра.
    Возвращает последнее состояние. Ствол не учится."""
    was, trunk.learning = trunk.learning, False
    try:
        trunk.reset()
        for f in clip:
            trunk.step(f)
        for _ in range(k_imag):
            trunk.step(trunk.predict()[0])
        return trunk.rs[-1].copy()
    finally:
        trunk.learning = was
        trunk.reset()


def features(trunk, clip):
    """Признак клипа для зонда: состояния обоих потоков (среднее и сдвиг конец − начало)."""
    T = len(clip)
    what = trunk.embed(clip, stream="what").reshape(T, -1)
    where = trunk.embed(clip, stream="where").reshape(T, -1)
    return np.concatenate([what.mean(0), what[-1] - what[0], where.mean(0), where[-1] - where[0]])


def ridge_probe(X, y, n_classes, alpha=10.0, seed=0):
    """Точность гребневого зонда на отложенной половине (разбиение стратифицировано)."""
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for c in range(n_classes):
        idx = rng.permutation(np.flatnonzero(y == c))
        tr += list(idx[: len(idx) // 2])
        te += list(idx[len(idx) // 2 :])
    tr, te = np.array(tr), np.array(te)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
    Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
    Y = np.eye(n_classes)[y[tr]]
    W = np.linalg.solve(Xtr.T @ Xtr + alpha * np.eye(X.shape[1]), Xtr.T @ (Y - Y.mean(0)))
    return float(np.mean((Xte @ W).argmax(1) == y[te]))
