"""Эксперимент sb3: бейзлайны Stable-Baselines3 в утробе на отложенных сидах вех.

Строка журнала = агент на одном сиде; сводка по сидам через rliable (IQM, 95% CI).
Вердикт (санити-чек: среда обучаема стандартным RL): лучший обученный агент обходит
случайного по IQM больше чем на params.margin_pp. A2C на 20k шагов слаб — это сведение, не провал.
params.results — куда положить сводку (results/sb3_womb.json).
"""

import json
from pathlib import Path

import numpy as np

from milestones.baselines.sb3_womb import ALGOS, score
from milestones.seeds import rliable_iqm
from runs import journal, tracking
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
        tracking.artifact(path)
        print("→", path)
    for k, v in res.items():
        print(f"{k:7s} success={v['mean']:.1f}%  IQM={v.get('iqm', float('nan')):.1f}  CI95={v.get('ci95')}")
    best = max((k for k in res if k != "random"), key=lambda k: res[k]["iqm"])
    ok = res[best]["iqm"] > res["random"]["iqm"] + margin
    journal.append(log_path, cfg, seeds_of(cfg), "sb3 learnable", {"best": best, "iqm": res[best]["iqm"]}, ok)
    return {"sb3 learnable": ok}
