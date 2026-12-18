"""Вид «через живот»: растеризация сцены в размытый кадр 16×16 с шумом.

Каждый предмет рисуется гауссовым пятном (это и есть размытие), без matplotlib,
поэтому быстро. Координаты на входе нормированы в [0, 1].
"""

import numpy as np

SIZE = 16
_G = (np.arange(SIZE) + 0.5) / SIZE
_YY, _XX = np.meshgrid(_G, _G, indexing="ij")


def splat(frame, x, y, radius=0.06, intensity=1.0, blur=0.04):
    """Нарисовать пятно в нормированных координатах (y вверх)."""
    s = np.hypot(radius, blur)
    row = 1.0 - y  # строка 0 сверху
    frame += intensity * np.exp(-((_XX - x) ** 2 + (_YY - row) ** 2) / (2 * s * s))
    return frame


def finish(frame, noise=0.02, rng=None):
    if noise > 0:
        rng = rng if rng is not None else np.random.default_rng()
        frame = frame + rng.normal(0, noise, frame.shape)
    return np.clip(frame, 0.0, 1.5).astype(np.float32)


def blank():
    return np.zeros((SIZE, SIZE), dtype=np.float64)
