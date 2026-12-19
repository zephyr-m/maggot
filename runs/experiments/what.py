"""Веха 2.4 «связка что» (питч «первые месяцы», шаг 2, Г2, ZEP-87): python -m runs.run runs/what.json.

Зрение сида растёт как в 2.3 (runs.experiments.vision.grown). Связь звук ↔ картинка (heads.binding.What)
учится на ударах WHAT_DAY_MINUTES минут сцен мира: звук HIT_FRAMES кадров от громкого удара и
картинка HIT_FRAMES кадров до и после него. Зонд — удары отложенного дня (день зонда 2.3: зрение его
не видело), своя картинка против картинки удара другого понятия.
"""

import json
from pathlib import Path

import numpy as np

from heads.binding import HIT_FRAMES, What
from milestones import thresholds as T
from milestones.seeds import aggregate
from milestones.stage2 import m2_4_what as m24
from runs import journal, tracking
from runs.brains import brain, per_seed
from runs.config import ROOT, seeds_of
from runs.experiments.binding import LOUD
from runs.experiments.stage1 import plain
from runs.experiments.vision import _seed, grown
from worlds.postnatal import life


def hits(scenes):
    """Первый громкий удар каждой сцены с одним предметом: (понятие, звук, кадры картинки)."""
    out = []
    for sc in scenes:
        loud = [k for k, imp, _, _ in sc.hits if imp > LOUD and k + HIT_FRAMES <= len(sc.frames)]
        if len(sc.concepts) == 1 and loud:
            k = loud[0]
            out.append(
                (
                    sc.concepts[0],
                    sc.sound[k : k + HIT_FRAMES].ravel(),
                    sc.frames[max(0, k - HIT_FRAMES) : k + HIT_FRAMES],
                )
            )
    return out


def what(parent, seed):
    """Веха 2.4 на одном сиде: parent — родительская метакогниция при рождении (её глаза)."""
    see = grown(seed).see
    look = {
        "vision": lambda fr: see(fr).mean(0),
        "eyes": lambda fr: parent.space.infer(fr.reshape(len(fr), -1).astype(float))[0].mean(0),
    }
    day = hits(life.scenes(_seed(seed, 6), T.WHAT_DAY_MINUTES))
    test = hits(life.scenes(_seed(seed, 4), T.WHAT_TEST_MINUTES))
    sound, sound_t = np.array([h[1] for h in day]), np.array([h[1] for h in test])
    concepts, rng = [h[0] for h in test], np.random.default_rng(seed)
    aucs = {}
    for name, f in look.items():
        pic, pic_t = np.array([f(h[2]) for h in day]), np.array([f(h[2]) for h in test])
        aucs[name] = m24.own_vs_other(What().learn(sound, pic).match(sound_t, pic_t), concepts, rng)
        if name == "vision":  # контроль: те же удары, пары перемешаны
            shuffled = What().learn(sound, pic[rng.permutation(len(pic))])
            aucs["shuffled"] = m24.own_vs_other(shuffled.match(sound_t, pic_t), concepts, rng)
    res = m24.check(aucs)
    res.details["n"] = {"day": len(day), "test": len(test)}
    return res


def _one(seed):
    """2.4 на одном сиде с мозгом из кэша (runs.brains)."""
    return what(brain(seed), seed)


def run(cfg, ck, log_path):
    seeds = seeds_of(cfg)
    todo = [s for s in seeds if not ck.done(f"{s}/2.4")]
    for seed, res in zip(todo, per_seed(_one, todo), strict=True):  # сиды параллельно (ZEP-79)
        journal.append(log_path, cfg, seed, res.name, plain(res.metrics), res.passed)
        ck.finish(f"{seed}/2.4", res)
        print(f"seed {seed} 2.4: done", flush=True)
    per = [ck.result(f"{s}/2.4") for s in seeds]
    agg = aggregate(per)
    print(agg, flush=True)
    summary = {
        "2.4": {
            "passed": agg.passed,
            "metrics": plain(agg.metrics),
            "per_criterion": plain(agg.details.get("per_criterion", {})),
            "auc": plain([{**r.details["auc"], **r.details["n"]} for r in per]),
        }
    }
    if "results" in cfg.params:
        path = Path(ROOT) / cfg.params["results"]
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=1))
        tracking.artifact(path)
        print(f"→ {path}", flush=True)
    return {"2.4": agg.passed}
