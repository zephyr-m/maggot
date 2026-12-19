"""Ночи после рождения (ZEP-77): python -m runs.run runs/nights.json.

Те же дни, что у вехи 2.0 (runs/experiments/birth.py: день 1 на руках, потом мир), но после
каждого дня ночь: подсознание переносит быструю память в себя (heads.replay) вперемешку со
снами эталона об утробе. Меряем ошибку мира после каждого дня и каждой ночи, утробу, отпечаток
эталона и сколько слотов освободила ночь. Порога нет: гипотеза задачи — падение ошибки мира
после дня 1 не меньше GAIN_MIN_PP %; вердикт пишется в сводку как есть.
"""

import copy
import json
from functools import partial
from pathlib import Path

import numpy as np

from heads.replay import Replay, attach
from parent.gestation import born, heldout_womb, womb_of
from runs import journal, tracking
from runs.config import ROOT, seeds_of
from runs.experiments.birth import WOMB_CLIPS, WORLD_MINUTES, _seed, days, error, live
from worlds.postnatal import life

GAIN_MIN_PP = 2.0  # гипотеза ZEP-77: ошибка мира падает и после дня 1


def nights(parent, seed):
    """Дни и ночи на одном сиде: кривые ошибки, утроба, отпечаток, слоты по ночам."""
    womb_test = heldout_womb(seed)[1][:WOMB_CLIPS]
    world = life.clips(_seed(seed, 9), WORLD_MINUTES, held=False)
    kid, replay, rng = copy.deepcopy(parent), Replay(), np.random.default_rng(seed)
    attach(kid, replay)
    womb0, curve, freed = error(parent, womb_test), [error(kid, world)], []
    for day in days(seed, bridge=True):
        live(kid, day)
        curve.append(error(kid, world))
        freed.append(replay.night(kid, rng))
        curve.append(error(kid, world))
    after_day1 = curve[2]  # рождение, день 1, ночь 1, …
    return {
        "world_day_night": curve,
        "slots_freed": freed,
        "slots_left": len(kid.fast.K),
        "womb_ratio": error(kid, womb_test) / womb0,
        "parent_drift": int(parent.fingerprint() != kid.fingerprint()),
        "gain_after_day1_pp": 100 * (1 - curve[-1] / after_day1),
    }


def run(cfg, ck, log_path):
    per = []
    for seed in seeds_of(cfg):
        parent = ck.blob(f"parent/{seed}", partial(born, seed, womb_of(seed)))
        unit = f"{seed}/nights"
        if not ck.done(unit):
            res = nights(parent, seed)
            journal.append(log_path, cfg, seed, "nights", res, res["gain_after_day1_pp"] >= GAIN_MIN_PP)
            ck.finish(unit, res)
        per.append(ck.result(unit))
        print(f"seed {seed} nights: done", flush=True)
    ok = all(r["gain_after_day1_pp"] >= GAIN_MIN_PP and r["parent_drift"] == 0 for r in per)
    summary = {"nights": {"passed": ok, "per_seed": per}}
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if "results" in cfg.params:
        path = Path(ROOT) / cfg.params["results"]
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=1))
        tracking.artifact(path)
        print(f"→ {path}", flush=True)
    return {"nights": ok}
