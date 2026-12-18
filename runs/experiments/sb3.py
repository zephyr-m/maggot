"""Эксперимент sb3: бейзлайны Stable-Baselines3 в утробе на отложенных сидах вех.

Строка журнала = агент на одном сиде; сводка по сидам через rliable (IQM, 95% CI).
Вердикт: обученный агент обходит случайного по IQM больше чем на params.margin_pp.
params.results — куда положить сводку (results/sb3_womb.json).
"""

import json
from pathlib import Path

import numpy as np

from baselines.sb3_womb import ALGOS, score
from milestones.seeds import rliable_iqm
from runs import journal
from runs.config import ROOT, seeds_of


def run(cfg, ck, log_path):
    ts = int(cfg.params.get("timesteps", 20000))
    algos = ("random", *cfg.params.get("algos", ALGOS))
    margin = float(cfg.params.get("margin_pp", 20.0))
    scores = {}
    for algo in algos:
        for seed in seeds_of(cfg):
            unit = f"{seed}/sb3/{algo}"
            if not ck.done(unit):
                ck.finish(unit, score(algo, seed, ts))
            scores.setdefault(algo, []).append(ck.result(unit))
            journal.append(log_path, cfg, seed, f"sb3 {algo}", {"success_pp": scores[algo][-1]}, None)
    res = {k: {"per_seed": v, "mean": float(np.mean(v)), **rliable_iqm(v)} for k, v in scores.items()}
    if "results" in cfg.params:
        path = Path(ROOT) / cfg.params["results"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"timesteps": ts, "metric": "success_pp", "results": res}, indent=2))
        print("→", path)
    verdicts = {}
    for k, v in res.items():
        print(f"{k:7s} success={v['mean']:.1f}%  IQM={v.get('iqm', float('nan')):.1f}  CI95={v.get('ci95')}")
        if k != "random":
            verdicts[f"sb3 {k} > random"] = v["iqm"] > res["random"]["iqm"] + margin
    return verdicts
