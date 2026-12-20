"""Веха 2.9 «постоянство объекта» (ZEP-121, питч permanence): python -m runs.run runs/permanence.json.

На сид — PERM_TRIALS проб пряток (worlds/room3d/hide.py) со сканами вещей (scans.SCANS): каждая
игрушка в трёх исходах, «возможно», «невозможно», контроль. Шаг 2 питча — мозг как есть:
удивление — ошибка предсказания родительской метакогниции сида при рождении (runs.brains), кадр
16×16 серым из двух глаз, как в 2.0. Память о спрятанном (навык сознания) — шаг 3.
"""

import numpy as np

from milestones import thresholds as T
from milestones.stage2 import m2_9_permanence as m29
from runs.brains import brain
from runs.experiments import agency
from worlds.room3d import hide, scans
from worlds.room3d import room as room3d


def things(seed):
    """Игрушки проб сида: разные сканы, по сиду."""
    rng = np.random.default_rng(seed * 100 + 60)
    return [str(n) for n in rng.choice(sorted(scans.SCANS), T.PERM_TRIALS, replace=False)]


def permanence(seed, model=None, **room):
    """Веха 2.9 на одном сиде; model — чья метакогниция (None — сида при рождении; УЗИ живого — жизни,
    ZEP-142), room — как у room3d.Room."""
    model = brain(seed) if model is None else model
    model.learning = False
    out = {kind: [] for kind in hide.KINDS}
    for j, thing in enumerate(things(seed)):
        for kind in hide.KINDS:
            frames, phases = hide.trial(kind, seed * 100 + 60 + j, thing=thing, **room)
            seen = [room3d.to_parent(e) for e in frames]
            out[kind].append(m29.surprise(model, seen, phases.index("lift")))
    return m29.check(out["possible"], out["impossible"], out["control"])


def run(cfg, ck, log_path):
    """Веха 2.9 по сидам: отчёт как у 2.5 (agency.run), удивление по пробам."""
    return agency.run(cfg, ck, log_path, permanence, "2.9", "trials")
