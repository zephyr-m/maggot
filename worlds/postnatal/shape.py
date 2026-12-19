"""Канал формы после рождения (ZEP-75): поле расстояний сцены (SDF) 16×16 на кадр.

Как «потрогать» сцену: в каждой точке — расстояние до ближайшего предмета (в долях кадра),
внутри предмета — отрицательное. Берётся из тех же силуэтов, что и картинка
(concepts.Concept.sdf), но не зависит от яркости и ширмы: форму спрятанного предмета
видно (на ощупь), а на картинке нет. Поле обрезано: дальше CLIP предмет «не чувствуется».
"""

import numpy as np

SIZE = 16
CLIP = 0.25
_G = (np.arange(SIZE) + 0.5) / SIZE
_X, _Y = np.meshgrid(_G, 1.0 - _G)  # строка 0 сверху


def field(things):
    """Поле расстояний сцены (SIZE, SIZE) по предметам picture.Thing."""
    d = np.full((SIZE, SIZE), CLIP)
    for t in things:
        c, s = np.cos(-t.angle), np.sin(-t.angle)
        dx, dy = (_X - t.x) / t.radius, (_Y - t.y) / t.radius
        d = np.minimum(d, t.concept.sdf(c * dx - s * dy, s * dx + c * dy) * t.radius)
    return np.clip(d, -CLIP, CLIP).astype(np.float32)
