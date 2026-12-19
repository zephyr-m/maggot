"""Веха 2.6 «тяжёлое бьёт сильнее» (питч «первые месяцы», шаг 4, Г4, ZEP-57): python -m runs.run runs/heavy.json.

Зрение сида растёт как в 2.3 (runs.experiments.vision.grown). Ожидание громкости (heads.binding.Loudness)
учится на первом громком ударе каждой сцены с одним предметом за HEAVY_DAY_MINUTES минут мира:
картинка HIT_FRAMES кадров до удара → log начала звука. Тяжесть предмета — плотность материала × размер²
(worlds.postnatal.concepts); «тяжёлый» — выше медианы ударов дня. Зонд — удары отложенного дня.
"""

import json
from pathlib import Path

import numpy as np

from heads.binding import HIT_FRAMES, Loudness, onset
from milestones import thresholds as T
from milestones.seeds import aggregate
from milestones.stage2 import m2_6_heavy as m26
from runs import journal, tracking
from runs.brains import RUN, brain, per_seed
from runs.config import ROOT, seeds_of
from runs.experiments.binding import LOUD
from runs.experiments.stage1 import plain
from runs.experiments.vision import _seed, grown
from worlds.postnatal import life
from worlds.postnatal.concepts import CONCEPTS


def hits(scenes):
    """Первый громкий удар сцен с одним предметом: (log громкости, кадры до удара, тяжесть)."""
    out = []
    for sc in scenes:
        y = onset(sc.sound)
        loud = [k for k, imp, _, _ in sc.hits if imp > LOUD and k >= HIT_FRAMES and y[k] > 0]
        if len(sc.concepts) == 1 and loud:
            c, k = CONCEPTS[sc.concepts[0]], loud[0]
            out.append(
                (
                    float(np.log(y[k])),
                    (sc.frames[k - HIT_FRAMES : k], sc.sharp[k - HIT_FRAMES : k]),
                    c.mat.density * c.size**2,
                )
            )
    return out


def heavy(parent, seed):
    """Веха 2.6 на одном сиде: parent — родительская метакогниция при рождении (её глаза)."""
    see = grown(seed).see
    look = {
        "vision": lambda fr: see(fr[1]).mean(0),  # глаза сознания: чёткий кадр 64×64 (ZEP-96)
        "eyes": lambda fr: parent.space.infer(fr[0].reshape(len(fr[0]), -1).astype(float))[0].mean(0),
    }
    day = hits(life.scenes(_seed(seed, 6), T.HEAVY_DAY_MINUTES))
    test = hits(life.scenes(_seed(seed, 4), T.HEAVY_TEST_MINUTES))
    loud, loud_t = np.array([h[0] for h in day]), np.array([h[0] for h in test])
    weight = np.median([h[2] for h in day])
    fake = m26.swapped(loud_t, [h[2] > weight for h in test], np.random.default_rng(seed))
    acc = {"blind": m26.pair_acc(np.full(len(test), loud.mean()), loud_t, fake)}
    for name, f in look.items():
        pic, pic_t = np.array([f(h[1]) for h in day]), np.array([f(h[1]) for h in test])
        acc[name] = m26.pair_acc(Loudness().learn(pic, loud).expect(pic_t), loud_t, fake)
    res = m26.check(acc)
    res.details["n"] = {"day": len(day), "test": len(test)}
    return res


def _one(seed):
    """2.6 на одном сиде с мозгом из кэша (runs.brains)."""
    return heavy(brain(seed), seed)


def run(cfg, ck, log_path):
    seeds = seeds_of(cfg)
    todo = [s for s in seeds if not ck.done(f"{s}/2.6")]
    for seed, res in zip(
        todo, per_seed(_one, todo, RUN), strict=True
    ):  # сиды параллельно (ZEP-79), итог из кэша (ZEP-107)
        journal.append(log_path, cfg, seed, res.name, plain(res.metrics), res.passed)
        ck.finish(f"{seed}/2.6", res)
        print(f"seed {seed} 2.6: done", flush=True)
    per = [ck.result(f"{s}/2.6") for s in seeds]
    agg = aggregate(per)
    print(agg, flush=True)
    summary = {
        "2.6": {
            "passed": agg.passed,
            "metrics": plain(agg.metrics),
            "per_criterion": plain(agg.details.get("per_criterion", {})),
            "acc_pp": plain([{**r.details["acc_pp"], **r.details["n"]} for r in per]),
        }
    }
    if "results" in cfg.params:
        path = Path(ROOT) / cfg.params["results"]
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=1))
        tracking.artifact(path)
        print(f"→ {path}", flush=True)
    return {"2.6": agg.passed}
