"""Дни после рождения: сцены мира как клипы с телом, как в утробе (ZEP-76, питч рождения Г2).

Клип — LENGTH кадров сцены подряд (20 Гц, как в утробе) с телесным входом той же раскладки
(worlds.prenatal.womb.BodyClip): команды нет (новорождённый лежит), опора есть всегда
(руки или кроватка), сердце мамы слышно только «на руках».
«На руках» мир ещё и тихий: в эпизоде одно понятие и спокойное событие (CALM).
Мир шире — расписание как есть: пары понятий, падения, прыжки, удары.
Сиды — dev; запечатанные 2001–2010 не проходят ни в расписание, ни в сцену.
"""

from dataclasses import replace

import numpy as np

from worlds.postnatal.mother import schedule
from worlds.postnatal.world import scene
from worlds.prenatal.heartbeat import heartbeat
from worlds.prenatal.womb import BODY_DIM, N_CMD, BodyClip

LENGTH = 16  # кадров в клипе, как клип утробы
CALM = ("лежит", "появляется", "прячется", "выглядывает")  # «на руках»: без падений и ударов
SUPPORT = 1.0  # опора: держат на руках или лежит в кроватке


def episodes(seed, minutes, calm=False):
    """Эпизоды дня: расписание сида; calm — одно понятие и спокойное событие."""
    eps = schedule.make(seed, minutes)
    if not calm:
        return eps
    rng = np.random.default_rng(seed)
    return [replace(ep, concepts=ep.concepts[:1], event=CALM[rng.integers(len(CALM))]) for ep in eps]


def scenes(seed, minutes, calm=False):
    """Сцены дня: три грани каждого эпизода (кадр, звук, форма)."""
    return [scene(ep, seed=seed * 1000 + k) for k, ep in enumerate(episodes(seed, minutes, calm))]


def clips(seed, minutes, held, calm=False, length=LENGTH):
    """Клипы дня: кадры сцен эпизодов, нарезанные по length, с телом; held — сердце мамы слышно."""
    rng = np.random.default_rng(seed)
    out = []
    for sc in scenes(seed, minutes, calm):
        frames = sc.frames
        for i in range(0, len(frames) - length + 1, length):
            body = np.zeros((length, BODY_DIM), np.float32)
            body[:, N_CMD + 2] = SUPPORT
            if held:
                body[:, N_CMD + 3] = heartbeat(rng, length)
            out.append(BodyClip(frames[i : i + length], body))
    return out
