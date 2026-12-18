"""Эксперимент ultrasound: УЗИ родительской метакогниции от зачатия до рождения (ZEP-26, ZEP-38).

После рождения — УЗИ «три головы» по ночам почкования (ultrasound.heads, ZEP-71).
Родительская метакогниция растёт одним путём (parent.gestation.gestate), на каждой неделе календаря —
срез (ultrasound.scan). Строка журнала = неделя одного сида. params.results —
куда положить сводку и картинку (results/ultrasound.json, .png).
"""

import json
from pathlib import Path

from parent.gestation import BIRTH, CALENDAR, gestate, womb_of
from runs import journal, tracking
from runs.config import ROOT, seeds_of
from runs.experiments.budding import budding
from ultrasound import heads
from ultrasound.report import SHOW, plot, signals, summary
from ultrasound.scan import picture, scan, scan_sets


def run(cfg, ck, log_path):
    res, pics, per_seed = {}, {}, []
    seeds = seeds_of(cfg)
    for seed in seeds:
        unit = f"{seed}/ultrasound"
        if not ck.done(unit):
            sets = scan_sets(seed, cfg.params.get("n_per_class", 60))
            out = {}
            for w, t in gestate(seed, womb_of(seed), CALENDAR):
                out[w] = scan(t, sets)
                if seed == seeds[0] and w in SHOW:
                    out[f"pic/{w}"] = picture(t, sets)
                journal.append(log_path, cfg, seed, f"УЗИ нед {w}", signals(out[w]), None)
                print(f"seed {seed} нед {w:2d}: done", flush=True)
                if w == BIRTH:  # три головы по ночам почкования (ZEP-71)

                    def three(meta, snaps, data, out=out):
                        out["heads"] = heads.nights(meta, snaps, data)

                    budding(t, seed, scan=three)
            ck.finish(unit, out)
        for k, v in ck.result(unit).items():
            if k == "heads":
                per_seed.append(v)
            elif isinstance(k, str):
                pics[int(k.split("/")[1])] = v
            else:
                res.setdefault(k, []).append(v)
    summ = summary(res)
    if "results" in cfg.params:
        base = Path(ROOT) / cfg.params["results"]
        three = heads.summary(per_seed)
        base.with_suffix(".json").write_text(
            json.dumps({**summ, "heads": three}, ensure_ascii=False, indent=1)
        )
        plot(summ, pics, base.with_suffix(".png"), three)
        tracking.artifact(base.with_suffix(".json"))
        tracking.artifact(base.with_suffix(".png"))
        print(f"→ {base}.json, .png", flush=True)
    return {}
