"""Спонтанная активность «утробы»: волны, как волны сетчатки плода (Shatz 1996;
Meister et al. 1991, https://doi.org/10.1126/science.2035024).

Волна стартует в случайной точке, расходится кольцом с постоянной скоростью и гаснет.
Новая волна начинается не раньше, чем погасла прошлая (рефрактерный период).
Смысла и правил в волнах нет: они учат различать, не уча фактам.
Кадр 16×16, размыт по построению (гладкое кольцо), с шумом, как в render16.
"""
import numpy as np

from worlds import render16

_G = (np.arange(render16.SIZE) + 0.5) / render16.SIZE
_YY, _XX = np.meshgrid(_G, _G, indexing="ij")


def wave_clip(rng, n_frames=16, noise=0.02):
    out = np.empty((n_frames, render16.SIZE, render16.SIZE), np.float32)
    t0, cx, cy, v, w, life = -1, 0.0, 0.0, 0.0, 0.0, 0
    refractory = 0
    for t in range(n_frames):
        if t0 < 0 and refractory <= 0:                       # новая волна
            t0, cx, cy = t, *rng.uniform(0.0, 1.0, 2)
            v, w = rng.uniform(0.04, 0.09), rng.uniform(0.05, 0.1)
            life = int(rng.integers(8, 14))
        f = render16.blank()
        if t0 >= 0:
            age = t - t0
            r = np.hypot(_XX - cx, _YY - cy)
            f += np.exp(-0.5 * ((r - v * age) / w) ** 2) * np.exp(-age / life)
            if age >= life:
                t0, refractory = -1, int(rng.integers(1, 4))
        else:
            refractory -= 1
        out[t] = render16.finish(f, noise, rng)
    return out


def wave_clips(rng, n, n_frames=16):
    return [wave_clip(rng, n_frames) for _ in range(n)]
