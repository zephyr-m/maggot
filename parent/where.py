"""Поток «где» (дорсальный путь, Ungerleider & Mishkin 1982): латеральное торможение.

Каждая точка кадра конкурирует с соседями 3×3: выживает только локальный максимум,
который сильнее доли rel от самого сильного отклика кадра (дивизивная нормализация,
Carandini & Heeger 2012). Выжившие точки размываются в популяционный код (σ пикс.)
и нормируются. Код говорит, где предметы, но не какие они: яркость и размер
пятна в нём почти не видны. Механизм, а не содержание (§10): ни одного правила физики.
"""

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter


def where_code(frame, rel=0.3, sigma=1.5):
    f = np.asarray(frame, float).reshape(16, 16)
    peaks = (f == maximum_filter(f, 3)) & (f > rel * f.max())
    g = gaussian_filter(peaks.astype(float), sigma)
    return (g / (np.linalg.norm(g) + 1e-8)).ravel()
