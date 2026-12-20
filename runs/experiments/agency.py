"""Веха 2.5 «это сделал я» (питч «первые месяцы», шаг 3, Г3): python -m runs.run runs/agency.json.

Опыт Rovee-Collier (1969) с мобилем, как у младенца 2–3 мес: покой (мобиль висит, ножка не
привязана) → обучение (ножка привязана лентой: толчок качает мобиль) → угасание (ленту сняли).
Сознание (heads.consciousness.Agency) начинает вспышки лепета ножки и чаще, когда свой толчок
объясняет, что видят глаза: ускорение предмета, за которым они следят (heads.vision.gaze).
Спаренный (yoked control, Watson 1972): другой младенец, мобиль качается в такты толчков
привязанного, а не своих. Мера — темп толчков при обучении / в покое (learning ratio).
"""

import json
from itertools import pairwise
from pathlib import Path

import numpy as np

from heads.consciousness import Agency
from heads.vision import gaze
from milestones import thresholds as T
from milestones.seeds import aggregate
from milestones.stage2 import m2_5_agency as m25
from runs import journal, tracking
from runs.brains import RUN, per_seed
from runs.config import ROOT, seeds_of
from runs.experiments.stage1 import plain
from worlds.postnatal.mobile import MobileEnv
from worlds.postnatal.world import FPS
from worlds.prenatal.babbling import N_ACTIONS

TOY = "мяч"


def _phases():
    return [
        round(m * 60 * FPS)
        for m in (T.AGENCY_BASELINE_MIN, T.AGENCY_ACQUISITION_MIN, T.AGENCY_EXTINCTION_MIN)
    ]


def _where(frame, last):
    """Где предмет для глаз; не видно — там же, где был."""
    g = gaze(frame)
    return np.asarray(last if g is None else g, float)


def session(seed, yoked=None):
    """Одна сессия: темп толчков по фазам и такты, когда мобиль качнулся. yoked — такты чужих толчков."""
    rng, n = np.random.default_rng(seed), _phases()
    env = MobileEnv(tied=False, concept=TOY)
    frame, _ = env.reset(seed=seed, options={"yoked": np.zeros(sum(n), bool) if yoked is None else yoked})
    agent, burst, act = Agency(), 0, 0
    p0 = p1 = _where(frame, (0.0, 0.0))
    kicked, pushed = [], []
    for phase, frames in enumerate(n):
        env.tied = yoked is None and phase == 1  # лента только при обучении
        for _ in range(frames):
            if burst:  # вспышка лепета длится 2–5 кадров
                burst -= 1
            elif act:  # после вспышки — кадр покоя
                act = 0
            elif agent.start(rng):
                act, burst = int(rng.integers(1, N_ACTIONS)), int(rng.integers(1, 5))
            frame, _, _, _, info = env.step(act)
            p2 = _where(frame, p1)
            agent.see(info["kicked"], float(np.linalg.norm(p2 - 2 * p1 + p0)))  # ускорение предмета
            p0, p1 = p1, p2
            kicked.append(info["kicked"])
            pushed.append(info["pushed"])
    k, edges = np.array(kicked, float), np.cumsum([0, *n])
    rate = [float(k[a:b].mean()) for a, b in pairwise(edges)]
    return rate, np.array(pushed)


def agency(seed):
    """Веха 2.5 на одном сиде: привязанный младенец и спаренный с ним."""
    tied, pushed = session(seed * 100 + 90)
    yoked, _ = session(seed * 100 + 91, yoked=pushed)
    return m25.check(tied, yoked)


def run(cfg, ck, log_path, fn=agency, key="2.5", detail="kick_rate"):
    """Веха по сидам: fn(seed) — итог сида, key — имя вехи в чекпоинте и сводке (2.5h — на руках),
    detail — что из итога сида класть в сводку (2.7 — доля захватов по дням)."""
    seeds = seeds_of(cfg)
    todo = [s for s in seeds if not ck.done(f"{s}/{key}")]
    for seed, res in zip(
        todo, per_seed(fn, todo, RUN), strict=True
    ):  # сиды параллельно (ZEP-79), итог из кэша (ZEP-107)
        journal.append(log_path, cfg, seed, res.name, plain(res.metrics), res.passed)
        ck.finish(f"{seed}/{key}", res)
        print(f"seed {seed} {key}: done", flush=True)
    per = [ck.result(f"{s}/{key}") for s in seeds]
    agg = aggregate(per)
    print(agg, flush=True)
    summary = {
        key: {
            "passed": agg.passed,
            "metrics": plain(agg.metrics),
            "per_criterion": plain(agg.details.get("per_criterion", {})),
            detail: plain([r.details[detail] for r in per]),
        }
    }
    if "results" in cfg.params:
        path = Path(ROOT) / cfg.params["results"]
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=1))
        tracking.artifact(path)
        print(f"→ {path}", flush=True)
    return {key: agg.passed}
