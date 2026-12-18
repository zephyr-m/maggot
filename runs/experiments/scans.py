"""Эксперимент ultrasound: УЗИ ствола от зачатия до рождения (ZEP-26, ZEP-38).

Ствол растёт одним путём (trunk.gestation.gestate), на каждой неделе календаря —
срез (ultrasound.scan). Строка журнала = неделя одного сида. params.results —
куда положить сводку и картинку (results/ultrasound.json, .png).
"""

import json
from pathlib import Path

from runs import journal, tracking
from runs.config import ROOT, seeds_of
from trunk.gestation import CALENDAR, gestate
from ultrasound.report import SHOW, plot, summary
from ultrasound.scan import picture, scan, scan_sets


def run(cfg, ck, log_path):
    res, pics = {}, {}
    seeds = seeds_of(cfg)
    for seed in seeds:
        unit = f"{seed}/ultrasound"
        if not ck.done(unit):
            sets = scan_sets(seed, cfg.params.get("n_per_class", 60))
            out = {}
            for w, t in gestate(seed, weeks=CALENDAR):
                out[w] = scan(t, sets)
                if seed == seeds[0] and w in SHOW:
                    out[f"pic/{w}"] = picture(t, sets)
                journal.append(log_path, cfg, seed, f"УЗИ нед {w}", _row(out[w]), None)
                print(f"seed {seed} нед {w:2d}: done", flush=True)
            ck.finish(unit, out)
        for k, v in ck.result(unit).items():
            if isinstance(k, str):
                pics[int(k.split("/")[1])] = v
            else:
                res.setdefault(k, []).append(v)
    summ = summary(res)
    if "results" in cfg.params:
        base = Path(ROOT) / cfg.params["results"]
        base.with_suffix(".json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
        plot(summ, pics, base.with_suffix(".png"))
        tracking.artifact(base.with_suffix(".json"))
        tracking.artifact(base.with_suffix(".png"))
        print(f"→ {base}.json, .png", flush=True)
    return {}


def _row(r):
    reflex = {f"reflex_{k}": v for k, v in r["reflex"].items()}
    return {**r["probes"], "pred_err": r["pred_err"], "surprise": r["surprise"], **r["seeking"], **reflex}
