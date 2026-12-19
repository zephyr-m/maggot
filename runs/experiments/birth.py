"""Веха 2.0 «рождение» (ZEP-76, питч рождения, шаг 4): python -m runs.run runs/birth.json.

Родительская метакогниция рождается на 38 нед (та же, что у вех стадии 1) и дальше не учится
(Г3): днём учится только быстрая память. Дни после рождения (worlds.postnatal.life):
  мост (Г2)      — день 1 «на руках» (сердце мамы, мир тихий), дни 2…BIRTH_DAYS — мир шире;
  резкая смена   — все дни сразу мир, без рук и сердца (соперник моста, только отчёт).
Замеры (все без обучения, через parent.frozen): ошибка ожидания кадра на отложенных сценах мира
и на отложенной утробе при рождении и после дней, потолок сжатия, ожидание сердца на руках.
Головы кадр не предсказывают, поэтому в 2.0 их нет; их жизнь после рождения — вехи 2.1–2.2.
"""

import copy
import json
from pathlib import Path

import numpy as np

from milestones import thresholds as T
from milestones.seeds import aggregate
from milestones.stage2 import m2_0_birth as m20
from parent.gestation import heldout_womb
from parent.parent import CONTEXT
from runs import journal, tracking
from runs.brains import RUN, brain, per_seed
from runs.config import ROOT, seeds_of
from runs.experiments.stage1 import plain
from worlds.postnatal import life
from worlds.prenatal.womb import N_CMD, body_of

WOMB_CLIPS = 40  # клипов отложенной утробы на замер
WORLD_MINUTES = 4.0  # минут отложенных сцен мира
ARMS_MINUTES = 2.0  # минут отложенных сцен «на руках» (сердце)


def _seed(seed, k):
    """Сид дня k после рождения: свой у каждого дня, отложенные сцены — k = 8, 9."""
    return seed * 10 + k


def error(parent, clips):
    """Средняя ошибка ожидания кадра с полным контекстом (t ≥ CONTEXT), без обучения."""
    return float(np.mean(np.concatenate([parent.errors(c)[CONTEXT:] for c in clips])))


def floor(parent, clips):
    """Потолок сжатия: ошибка восстановления кадра из латентов, на тех же кадрах."""
    X = np.concatenate([np.asarray(c, float).reshape(len(c), -1)[CONTEXT:] for c in clips])
    return float(np.mean(parent.space.infer(X)[1] ** 2))


def heart(parent, clips):
    """(ожидание сердца, сердце) по кадрам «на руках» с полным контекстом."""
    exp, got = [], []
    with parent.frozen():
        for c in clips:
            body = body_of(c)
            for t, (x, b) in enumerate(zip(c, body, strict=True)):
                if t >= CONTEXT:
                    exp.append(parent.expect_body(b[:N_CMD])[-1])
                    got.append(b[-1])
                parent.step(x, b)
            parent.reset()
    return exp, got


def live(parent, clips):
    """День: быстрая память учится на каждом кадре, медленные веса нет (online_lr = 0)."""
    parent.learning = True
    for c in clips:
        for x, b in zip(c, body_of(c), strict=True):
            parent.step(x, b)
        parent.reset()


def days(seed, bridge):
    """Клипы дней после рождения: мост — первый день на руках; иначе все дни мир."""
    m = T.BIRTH_DAY_MINUTES
    return [
        life.clips(_seed(seed, d), m, held=True, calm=True)
        if bridge and d == 0
        else life.clips(_seed(seed, d), m, held=False)
        for d in range(T.BIRTH_DAYS)
    ]


def birth(parent, seed):
    """Веха 2.0 на одном сиде: parent — родительская метакогниция при рождении."""
    womb_test = heldout_womb(seed)[1][:WOMB_CLIPS]
    world = life.clips(_seed(seed, 9), WORLD_MINUTES, held=False)
    arms = life.clips(_seed(seed, 8), ARMS_MINUTES, held=True, calm=True)
    floors = {"womb": floor(parent, womb_test), "world": floor(parent, world)}
    curves, kids = {}, {}
    for name, bridge in (("bridge", True), ("abrupt", False)):
        kid = copy.deepcopy(parent)
        curve = [error(kid, world)]
        for day in days(seed, bridge):
            live(kid, day)
            curve.append(error(kid, world))
        curves[name], kids[name] = curve, kid
    kid = kids["bridge"]
    womb = {"floor": floors["womb"], "birth": error(parent, womb_test), "end": error(kid, womb_test)}
    world_m = {"floor": floors["world"], "birth": curves["bridge"][0], "end": curves["bridge"][-1]}
    details = {"world_by_day": curves, "floor": floors, "slots": len(kid.fast.K)}
    return m20.check(parent.fingerprint(), kid.fingerprint(), womb, world_m, heart(kid, arms), details)


def _one(seed):
    """2.0 на одном сиде с мозгом из кэша (runs.brains)."""
    return birth(brain(seed), seed)


def run(cfg, ck, log_path):
    seeds = seeds_of(cfg)
    todo = [s for s in seeds if not ck.done(f"{s}/2.0")]
    for seed, res in zip(
        todo, per_seed(_one, todo, RUN), strict=True
    ):  # сиды параллельно (ZEP-79), итог из кэша (ZEP-107)
        journal.append(log_path, cfg, seed, res.name, plain(res.metrics), res.passed)
        ck.finish(f"{seed}/2.0", res)
        print(f"seed {seed} 2.0: done", flush=True)
    per = [ck.result(f"{s}/2.0") for s in seeds]
    agg = aggregate(per)
    print(agg, flush=True)
    summary = {
        "2.0": {
            "passed": agg.passed,
            "metrics": plain(agg.metrics),
            "per_criterion": plain(agg.details.get("per_criterion", {})),
            "world_by_day": plain([r.details["world_by_day"] for r in per]),
        }
    }
    if "results" in cfg.params:
        path = Path(ROOT) / cfg.params["results"]
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=1))
        tracking.artifact(path)
        print(f"→ {path}", flush=True)
    return {"2.0": agg.passed}
