"""Сетчатка глаза (ZEP-97, питч world3d Г5а): резкий центр, размытая периферия, резкость растёт по дням.

Готовая методология — многоразрешающая фовеация Geisler & Perry (1998): кадр размывается
гауссом нескольких ширин, каждый пиксель берёт ширину по своему эксцентриситету (дальше от
центра — шире), между уровнями — линейная смесь. Опора на ребёнка: у новорождённого острота
≈20/400 и периферия очень размыта, к полугоду острота растёт в несколько раз (Banks & Salapatek
1981; Atkinson 2000). Выбор по умолчанию (гипотеза): размытие края кадра SIGMA_BIRTH пикселей
при рождении и вдвое меньше каждые DOUBLING дней; круг FOVEA пикселей в центре всегда резкий.
"""

import numpy as np
from scipy.ndimage import gaussian_filter

SIGMA_BIRTH = 6.0  # размытие края кадра 64×64 в день рождения, пикселей
DOUBLING = 60.0  # дней, за которые размытие периферии уменьшается вдвое
FOVEA = 4.0  # радиус всегда резкого центра, пикселей
LEVELS = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)  # ширины гаусса пирамиды, пикселей


def edge_sigma(day):
    """Размытие края кадра в этот день жизни, пикселей."""
    return SIGMA_BIRTH * 2.0 ** (-day / DOUBLING)


def sigma_map(size, day):
    """Ширина размытия для каждого пикселя (size, size): 0 в центре, edge_sigma у края."""
    g = np.arange(size) - (size - 1) / 2
    ecc = np.hypot(*np.meshgrid(g, g))
    edge = ecc[0, size // 2]
    return edge_sigma(day) * np.clip((ecc - FOVEA) / (edge - FOVEA), 0, None)


def foveate(img, day):
    """Кадр глаза (H, W, C) uint8 → тот же кадр сетчаткой этого дня (uint8)."""
    x = img.astype(np.float32)
    s = np.clip(sigma_map(img.shape[0], day), LEVELS[0], LEVELS[-1])
    blurred = np.stack([x if w == 0 else gaussian_filter(x, (w, w, 0)) for w in LEVELS])
    i = np.clip(np.searchsorted(LEVELS, s) - 1, 0, len(LEVELS) - 2)
    lo, hi = np.take(LEVELS, i), np.take(LEVELS, i + 1)
    a = ((s - lo) / (hi - lo))[..., None]
    r, c = np.indices(s.shape)
    out = (1 - a) * blurred[i, r, c] + a * blurred[i + 1, r, c]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)
