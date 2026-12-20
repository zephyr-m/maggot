"""Веха 2.8 «повтор криво-косо» (питч world3d, шаг 6, Г3): повтор ближе к слову мамы, чем лепет.

Kuhl & Meltzoff (1996): к 3–5 мес младенец подражает гласным мамы, сначала криво. Мама говорит
22 слова H4; младенец повторяет каждое своим трактом. Лепет — его же случайные слова до повтора.
  closer_share = доля слов, где повтор ближе к маме, чем медиана лепета  ≥ VOICE_CLOSER_MIN
  babble_gain  = 1 − (повтор до мамы) / (лепет до мамы), среднее по словам ≥ VOICE_GAIN_MIN
В отчёте ещё: узнаётся ли повтор (ближайший к слову мамы повтор — свой, шанс 1/22) и сколько дала
подстройка на слух. Прогон — runs/experiments/voice.py.
"""

import numpy as np

from milestones import thresholds as T
from milestones.seeds import Criterion, check_single

NAME = "2.8 voice"
CRITERIA = [
    Criterion("closer_share", ">=", T.VOICE_CLOSER_MIN, T.WORST_SEED_TOL_FRAC),
    Criterion("babble_gain", ">=", T.VOICE_GAIN_MIN, T.WORST_SEED_TOL_FRAC),
]


def check(own, babble, first, cross):
    """own[w] — повтор до мамы, babble[w] — лепет до мамы (все пробы), first[w] — первая попытка
    до подстройки, cross[a][b] — повтор слова a до слова мамы b."""
    own, first, cross = np.asarray(own), np.asarray(first), np.asarray(cross)
    babble = np.asarray(babble)
    m = {
        "closer_share": float(np.mean(own < np.median(babble, axis=1))),
        "babble_gain": float(1.0 - own.mean() / babble.mean()),
    }
    details = {
        "words": {
            "own": own.tolist(),
            "first": first.tolist(),
            "babble": babble.mean(1).tolist(),
            "identified": float(np.mean(np.argmin(cross, axis=0) == np.arange(len(own)))),
            "chance": 1.0 / len(own),
            "hearing_gain": float(1.0 - own.mean() / first.mean()),
        }
    }
    return check_single(NAME, m, CRITERIA, details)
