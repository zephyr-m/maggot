"""Канал картинки после рождения (ZEP-22): кадр 16×16, как в утробе, но чётче.

В утробе мир виден «через живот»: пятна, размытие, шум (worlds/render16.py). После
рождения тот же размер кадра (родительская метакогниция видит 16×16), но предметы видны
силуэтами: каждый пиксель — доля, которую силуэт понятия занимает в нём (суперсэмплинг
4×4 по полю расстояний concepts.Concept.sdf). Яркость — от материала.

Ширма — прямоугольник впереди предметов: за ней предмет не виден («прячется»).
Координаты сцены нормированы в [0, 1], y вверх.
"""

from dataclasses import dataclass

import numpy as np

SIZE = 16
SS = 4  # суперсэмплинг: точек на пиксель по стороне
SCREEN = 0.3  # яркость ширмы
_G = (np.arange(SIZE * SS) + 0.5) / (SIZE * SS)
_X, _Y = np.meshgrid(_G, 1.0 - _G)  # строка 0 сверху


@dataclass(frozen=True)
class Thing:
    """Предмет на кадре: понятие, центр (x, y), поворот (рад), радиус в долях кадра."""

    concept: object
    x: float
    y: float
    angle: float
    radius: float


def coverage(thing):
    """Доля пикселя, занятая силуэтом (SIZE, SIZE)."""
    c, s = np.cos(-thing.angle), np.sin(-thing.angle)
    dx, dy = (_X - thing.x) / thing.radius, (_Y - thing.y) / thing.radius
    inside = thing.concept.sdf(c * dx - s * dy, s * dx + c * dy) < 0
    return inside.reshape(SIZE, SS, SIZE, SS).mean((1, 3))


def frame(things, screens=(), noise=0.01, rng=None):
    """Кадр: предметы по порядку (поздний поверх), потом ширмы (x0, y0, x1, y1), шум."""
    img = np.zeros((SIZE, SIZE))
    for t in things:
        a = coverage(t)
        img = img * (1 - a) + a * t.concept.mat.brightness
    for x0, y0, x1, y1 in screens:
        inside = (x0 <= _X) & (x1 >= _X) & (y0 <= _Y) & (y1 >= _Y)
        a = inside.reshape(SIZE, SS, SIZE, SS).mean((1, 3))
        img = img * (1 - a) + a * SCREEN
    if noise > 0:
        rng = rng if rng is not None else np.random.default_rng()
        img = img + rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 1.5).astype(np.float32)
