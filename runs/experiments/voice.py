"""Веха 2.8 «повтор криво-косо» (ZEP-102, питч world3d шаг 6, Г3 «а»): python -m runs.run runs/voice.json.

Как у младенца (Kuhl & Meltzoff 1996; модель DIVA, Guenther): сначала лепет — VOICE_BABBLE
случайных слов своим голосовым трактом (worlds.room3d.voice, VocalTractLab, тракт 6 мес), и
каждое он слышит своим ухом. Так копится карта «поза → звук» (heads.consciousness.Voice). Потом
мама говорит 22 слова H4 (пока синтез речи espeak-ng); на каждое — повтор по карте и VOICE_TRIES
проб рядом: он слышит себя и оставляет пробу, если она ближе к маме. Награды нет.
"""

import numpy as np

from heads.consciousness import Voice, distance
from milestones import thresholds as T
from milestones.stage2 import m2_8_voice as m28
from runs.experiments import agency
from worlds.postnatal.mother.words import WORDS
from worlds.room3d import voice


def session(seed):
    """Лепет и повторы: (повтор до мамы, лепет до мамы, первая попытка, повтор a до мамы b)."""
    rng = np.random.default_rng(seed)
    skill = Voice()
    for _ in range(T.VOICE_BABBLE):
        poses = voice.babble(rng)
        skill.babbled(poses, voice.hear(poses))
    return repeats(skill, rng)


def repeats(skill, rng):
    """Повторы слов мамы по карте skill (её же учат пробы): то же, что session, без лепета (УЗИ живого)."""
    moms = [voice.mother(w) for w in WORDS]
    reps, first = [], []
    for target in moms:
        _, heard, d = skill.repeat(target, voice.hear, voice.nudge, rng, T.VOICE_TRIES)
        reps.append(heard)
        first.append(d)
    own = [distance(r, m) for r, m in zip(reps, moms, strict=True)]
    babble = [[distance(h, m) for h in skill.heard] for m in moms]
    cross = [[distance(r, m) for m in moms] for r in reps]
    return own, babble, first, cross


def repeat(seed):
    """Веха 2.8 на одном сиде."""
    return m28.check(*session(seed * 100 + 80))


def run(cfg, ck, log_path):
    """Веха 2.8 по сидам: отчёт как у 2.5 (agency.run), расстояния по словам."""
    return agency.run(cfg, ck, log_path, repeat, "2.8", "words")
