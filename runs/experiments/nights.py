"""Ночи после рождения (ZEP-77): python -m runs.run runs/nights.json.

Те же дни, что у вехи 2.0 (runs/experiments/birth.py: день 1 на руках, потом мир), но после
каждого дня ночь: подсознание переносит быструю память в себя (heads.replay) вперемешку со
снами эталона об утробе. Меряем ошибку мира после каждого дня и каждой ночи, утробу, отпечаток
эталона и сколько слотов освободила ночь. УЗИ снов (ultrasound/dreams.py, ZEP-68): после ночи 1 —
сны ближе к настоящей утробе, чем перемешанные; лист картинок снов, дня и контроля — PNG рядом
со сводкой. Порога нет: гипотеза задачи — падение ошибки мира
после дня 1 не меньше GAIN_MIN_PP %; вердикт пишется в сводку как есть.
"""

import copy
import json
from pathlib import Path

import numpy as np

from heads.replay import Replay, attach
from parent.gestation import heldout_womb
from runs import journal, tracking
from runs.brains import RUN, brain, per_seed
from runs.config import ROOT, seeds_of
from runs.experiments.birth import WOMB_CLIPS, WORLD_MINUTES, _seed, days, error, live
from ultrasound import dreams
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
        if not freed:  # УЗИ снов после первого дня: свой генератор, ночь та же
            seen, sheet = dreams.scan(kid, np.concatenate(womb_test), np.random.default_rng(seed + 1))
            sheet["день (слоты памяти)"] = dreams.pictures(kid.fast.K[:: max(1, len(kid.fast.K) // 8)])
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
        "dreams": seen,
    }, sheet


def _one(seed):
    """nights на одном сиде с мозгом из кэша (runs.brains)."""
    return nights(brain(seed), seed)


def _sheet(cfg, seed, sheet):
    """Лист снов сида рядом со сводкой: results/nights_dreams_<сид>.png."""
    if "results" in cfg.params:
        path = Path(ROOT) / cfg.params["results"]
        dreams.sheet(path.with_name(f"{path.stem}_dreams_{seed}.png"), sheet)


def run(cfg, ck, log_path):
    seeds = seeds_of(cfg)
    todo = [s for s in seeds if not ck.done(f"{s}/nights")]
    for seed, (res, sheet) in zip(
        todo, per_seed(_one, todo, RUN), strict=True
    ):  # сиды параллельно (ZEP-79), итог из кэша (ZEP-107)
        _sheet(cfg, seed, sheet)
        journal.append(log_path, cfg, seed, "nights", res, res["gain_after_day1_pp"] >= GAIN_MIN_PP)
        ck.finish(f"{seed}/nights", res)
        print(f"seed {seed} nights: done", flush=True)
    per = [ck.result(f"{s}/nights") for s in seeds]
    ok = all(r["gain_after_day1_pp"] >= GAIN_MIN_PP and r["parent_drift"] == 0 for r in per)
    summary = {"nights": {"passed": ok, "per_seed": per}}
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if "results" in cfg.params:
        path = Path(ROOT) / cfg.params["results"]
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=1))
        tracking.artifact(path)
        print(f"→ {path}", flush=True)
    return {"nights": ok}
