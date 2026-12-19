"""Веха 2.5 на руках (ZEP-105, питч world3d шаг 3): python -m runs.run runs/hands.json.

Тот же опыт, что 2.5 на ножке (agency.py), но в 3D: ToddlerBot сидит, над коленями на нити висит
игрушка, правое запястье привязано к ней лентой (worlds/room3d/ribbon.py; Watanabe & Taga 2006 —
вариант Rovee-Collier с ручкой). Фазы те же: покой → лента → угасание. Сознание
(heads.consciousness.Agency) начинает рывки правой ручки и чаще, когда свой рывок объясняет то,
что видят глаза: ускорение картинки в центре взгляда (глаза смотрят на игрушку).
Спаренный (yoked control, Watson 1972): его игрушка движется точь-в-точь как у привязанного,
но лента не привязана — рывки его ручки её не трогают. Награды нет. Пороги — те же, что у 2.5.
"""

import json
from itertools import pairwise
from pathlib import Path

import numpy as np

from heads.consciousness import Agency
from milestones.seeds import aggregate
from milestones.stage2 import m2_5_agency as m25
from runs import journal, tracking
from runs.brains import RUN, per_seed
from runs.config import ROOT, seeds_of
from runs.experiments.agency import _phases
from runs.experiments.stage1 import plain
from worlds.room3d.room import Room

TOY = "птичка"  # фигурка мобиля: лёгкая (≈90 г), как фигурки в опыте Rovee-Collier
WAVE = "right_shoulder_pitch"  # взмах ручкой — плечо (стереотипия младенца, Thelen 1979)
JERK = (-0.3, -0.15)  # размах взмаха, рад: вниз-назад, от игрушки
NOISE = 0.01  # шум глаза эталона, как у кадра 2D-мобиля (worlds/postnatal/mobile.py)
CENTER = 0.25  # доля кадра от центра до края окна, где глаза ловят движение (центр взгляда)


def _motion(f0, f1, f2):
    """Ускорение картинки в центре взгляда: средний модуль второй разности кадров эталона 16×16."""
    s = f0.shape[0]
    a, b = round(s * (0.5 - CENTER)), round(s * (0.5 + CENTER))
    return float(np.abs(f2 - 2 * f1 + f0)[a:b, a:b].mean())


def _wave(room):
    """Индекс привода взмаха среди room.motors."""
    return [room.model.actuator(a).name for a in room.motors].index(f"{room.prefix}{WAVE}")


def session(seed, yoked=None):
    """Одна сессия: темп рывков ручки по фазам и путь игрушки (qpos, qvel) по кадрам.

    yoked — путь игрушки привязанного младенца: спаренная игрушка повторяет его, лента не привязана."""
    rng, n = np.random.default_rng(seed), _phases()
    room = Room(
        [TOY], seed=seed, real=False, pond=None, glade=False, mobile=True
    )  # как в прогоне 19.12: шар, комната
    arm = _wave(room)
    rest = room.data.ctrl[room.motors].copy()
    agent, burst, act, goal = Agency(), 0, 0, rest.copy()
    eye = np.random.default_rng([seed, 16])  # шум глаза — свой поток, как в 2D

    def look():
        gray = room.raw().astype(np.float32).mean((0, 3)) / 255.0  # глаза сознания 64×64 (ZEP-96)
        return gray + eye.normal(0.0, NOISE, gray.shape)

    f0 = f1 = look()
    kicked, path, t = [], [], 0
    for phase, frames in enumerate(n):
        room.tie(yoked is None and phase == 1)  # лента только при обучении
        for _ in range(frames):
            kick = False
            if burst:  # рывок длится 1–4 кадра: ручка идёт к цели
                burst -= 1
            elif act:  # после рывка — кадр покоя: ручка возвращается
                act, goal = 0, rest.copy()
            elif agent.start(rng):
                act, burst, kick = 1, int(rng.integers(1, 5)), True
                goal = rest.copy()
                goal[arm] += rng.uniform(*JERK)
            room.act(goal)
            room.step()
            if yoked is not None:  # спаренная игрушка движется как у привязанного
                room.pose(TOY, yoked[t])
            f2 = look()
            agent.see(kick, _motion(f0, f1, f2))
            f0, f1 = f1, f2
            kicked.append(kick)
            path.append(room.pose(TOY))
            t += 1
    room.close()
    k, edges = np.array(kicked, float), np.cumsum([0, *n])
    return [float(k[a:b].mean()) for a, b in pairwise(edges)], path


def hands(seed):
    """Веха 2.5 на руках на одном сиде: привязанный младенец и спаренный с ним."""
    tied, path = session(seed * 100 + 90)
    yoked, _ = session(seed * 100 + 91, yoked=path)
    return m25.check(tied, yoked, m25.HANDS)


def run(cfg, ck, log_path):
    seeds = seeds_of(cfg)
    todo = [s for s in seeds if not ck.done(f"{s}/2.5h")]
    for seed, res in zip(
        todo, per_seed(hands, todo, RUN), strict=True
    ):  # сиды параллельно (ZEP-79), итог из кэша (ZEP-107)
        journal.append(log_path, cfg, seed, res.name, plain(res.metrics), res.passed)
        ck.finish(f"{seed}/2.5h", res)
        print(f"seed {seed} 2.5 на руках: done", flush=True)
    per = [ck.result(f"{s}/2.5h") for s in seeds]
    agg = aggregate(per)
    print(agg, flush=True)
    summary = {
        "2.5h": {
            "passed": agg.passed,
            "metrics": plain(agg.metrics),
            "per_criterion": plain(agg.details.get("per_criterion", {})),
            "kick_rate": plain([r.details["kick_rate"] for r in per]),
        }
    }
    if "results" in cfg.params:
        path = Path(ROOT) / cfg.params["results"]
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=1))
        tracking.artifact(path)
        print(f"→ {path}", flush=True)
    return {"2.5h": agg.passed}
