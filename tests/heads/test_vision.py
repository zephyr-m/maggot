"""Зрение дозревает (веха 2.3): глаза следят за предметом, медленные признаки узнают его где угодно."""

import numpy as np

from heads.vision import Vision, follow, visible
from milestones.stage2 import m2_3_vision as m23


def _blob(x, y, kind, s=16):
    """Предмет kind в точке (x, y): 0 — квадрат 3×3, 1 — крест."""
    f = np.zeros((s, s))
    if kind == 0:
        f[y - 1 : y + 2, x - 1 : x + 2] = 1.0
    else:
        f[y, x - 1 : x + 2] = 1.0
        f[y - 1 : y + 2, x] = 1.0
    return f


def test_follow_centers_object_anywhere():
    a, b = follow([_blob(3, 4, 0), _blob(11, 9, 0)])
    assert np.allclose(a, b)  # где бы ни был — в центре взгляда одинаков
    assert visible(_blob(5, 5, 0)) and not visible(np.zeros((16, 16)))
    assert not follow([np.zeros((16, 16))]).any()  # смотреть не на что


def test_vision_tells_objects_apart_wherever_they_are():
    rng = np.random.default_rng(0)

    def day(n):
        frames, kinds = [], []
        for _ in range(n):  # предмет живёт 20 кадров и бродит по кадру
            k, x, y = int(rng.integers(2)), int(rng.integers(3, 10)), int(rng.integers(3, 10))
            for _ in range(20):
                x, y = (
                    int(np.clip(x + rng.integers(-1, 2), 2, 12)),
                    int(np.clip(y + rng.integers(-1, 2), 2, 11)),
                )
                frames.append(_blob(x, y, k) + rng.normal(0, 0.01, (16, 16)))
                kinds.append(k)
        return np.array(frames), np.array(kinds)

    (x, y), (xt, yt) = day(30), day(10)
    v = Vision().learn(x)
    assert m23.probe(v.see(x), y, v.see(xt), yt) > 95


def test_m2_3_vision_verdicts():
    good = {"vision": 70.0, "eyes": 55.0, "pixels": 55.0, "vision_yoked": 70.0}
    assert m23.check(good).passed
    assert not m23.check({**good, "eyes": 68.0}).passed  # глаза эталона не хуже
    assert not m23.check({**good, "pixels": 68.0}).passed  # пиксели не хуже
    assert not m23.check({**good, "vision_yoked": 75.0}).passed  # спаренный мобиль лучше своего
