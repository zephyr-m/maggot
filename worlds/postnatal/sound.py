"""Канал звука после рождения (ZEP-75): свой синтез удара, без готовых звуков.

Удар (world.Scene.hits: кадр, импульс, кто, обо что) звучит как несколько затухающих
синусоид (модальный синтез): основной тон от материала и размера (больше — ниже), обертоны
не кратны (как у твёрдых тел), затухание от материала (металл звенит, ткань глухо шлёпает),
громкость растёт с импульсом (log). Что слышит Опарыш на кадре — энергия в BANDS полосах
спектра (логарифмическая шкала частот), как грубая улитка.
"""

import numpy as np

from worlds.postnatal.concepts import CONCEPTS

RATE = 8000  # Гц
BANDS = 8
EDGES = np.geomspace(60, 3800, BANDS + 1)  # границы полос, Гц
PARTIALS = (1.0, 2.76, 5.40)  # обертоны твёрдого тела
FLOOR_MATERIAL = "дерево"
TIMBRE = {  # материал: (основной тон при size=1, Гц; затухание, 1/с)
    "резина": (180.0, 25.0),
    "дерево": (420.0, 30.0),
    "пластик": (650.0, 35.0),
    "мех": (140.0, 60.0),
    "ткань": (110.0, 70.0),
    "металл": (900.0, 6.0),
    "стекло": (1300.0, 10.0),
    "еда": (230.0, 55.0),
    "бумага": (520.0, 65.0),
    "живое": (300.0, 45.0),
    "вода": (160.0, 18.0),  # плеск о гладь пруда (worlds/room3d/water.py, ZEP-104)
}
WATER = "вода"
QUIET = 1e-3  # импульс ниже — не слышно


def _tone(material, size, loud, n):
    f0, decay = TIMBRE[material]
    t = np.arange(n) / RATE
    return loud * sum(np.sin(2 * np.pi * f0 / size * p * t) * np.exp(-decay * p * t) / p for p in PARTIALS)


def wave(hits, n_frames, fps):
    """Звук сцены: волна (n_frames · RATE / fps сэмплов)."""
    per = RATE // fps
    out = np.zeros(n_frames * per)
    for k, imp, who, other in hits:
        if imp < QUIET:
            continue
        loud = np.log1p(imp / 100.0)
        start, n = k * per, len(out) - k * per
        c = CONCEPTS[who]
        out[start:] += _tone(c.mat.name, c.size, loud, n)
        mat, size = (
            (WATER if other == WATER else FLOOR_MATERIAL, 3.0)
            if other not in CONCEPTS
            else (CONCEPTS[other].mat.name, CONCEPTS[other].size)
        )
        out[start:] += _tone(mat, size, 0.5 * loud, n)
    return out


def bands(w, fps):
    """Что слышно на каждом кадре: log(1 + энергия) в BANDS полосах (n_frames, BANDS)."""
    per = RATE // fps
    frames = w.reshape(-1, per)
    spec = np.abs(np.fft.rfft(frames * np.hanning(per), axis=1)) ** 2
    f = np.fft.rfftfreq(per, 1 / RATE)
    idx = np.digitize(f, EDGES) - 1
    out = np.stack([spec[:, idx == b].sum(1) for b in range(BANDS)], axis=1)
    return np.log1p(out / per).astype(np.float32)


def hear(hits, n_frames, fps):
    """Канал звука сцены: (n_frames, BANDS)."""
    return bands(wave(hits, n_frames, fps), fps)
