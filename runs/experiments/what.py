"""Веха 2.4 «связка что» (питч «первые месяцы», шаг 2, Г2, ZEP-87): python -m runs.run runs/what.json.

Зрение сида растёт как в 2.3 (runs.experiments.vision.grown). Связь звук ↔ картинка (heads.binding.What)
учится на ударах WHAT_DAY_MINUTES минут сцен мира: звук HIT_FRAMES кадров от громкого удара и
картинка HIT_FRAMES кадров до и после него. Зонд — удары отложенного дня (день зонда 2.3: зрение его
не видело), своя картинка против картинки удара другого понятия. 2.4′ (ZEP-89) — то же на дне
WHAT_PRIME_DAY_MINUTES минут и отложенных сценах WHAT_PRIME_TEST_MINUTES; зрение сида общее.
"""

import json
from pathlib import Path

import numpy as np

from heads.binding import HIT_FRAMES, What
from milestones import thresholds as T
from milestones.seeds import aggregate
from milestones.stage2 import m2_4_what as m24
from runs import journal, tracking
from runs.brains import RUN, brain, per_seed
from runs.config import ROOT, seeds_of
from runs.experiments.binding import LOUD
from runs.experiments.stage1 import plain
from runs.experiments.vision import _seed, grown
from worlds.postnatal import life


def hits(scenes):
    """Первый громкий удар каждой сцены с одним предметом: (понятие, звук, (кадры 16×16, 64×64))."""
    out = []
    for sc in scenes:
        loud = [k for k, imp, _, _ in sc.hits if imp > LOUD and k + HIT_FRAMES <= len(sc.frames)]
        if len(sc.concepts) == 1 and loud:
            k = loud[0]
            out.append(
                (
                    sc.concepts[0],
                    sc.sound[k : k + HIT_FRAMES].ravel(),
                    (
                        sc.frames[max(0, k - HIT_FRAMES) : k + HIT_FRAMES],
                        sc.sharp[max(0, k - HIT_FRAMES) : k + HIT_FRAMES],
                    ),
                )
            )
    return out


def what(parent, seed, see, minutes=(T.WHAT_DAY_MINUTES, T.WHAT_TEST_MINUTES), label=m24.NAME):
    """Веха 2.4 на одном сиде: parent — глаза эталона, see — зрение 2.3, minutes — (день, отложенные)."""
    look = {
        "vision": lambda fr: see(fr[1]).mean(0),  # глаза сознания: чёткий кадр 64×64 (ZEP-96)
        "eyes": lambda fr: parent.space.infer(fr[0].reshape(len(fr[0]), -1).astype(float))[0].mean(0),
    }
    day = hits(life.scenes(_seed(seed, 6), minutes[0]))
    test = hits(life.scenes(_seed(seed, 4), minutes[1]))
    sound, sound_t = np.array([h[1] for h in day]), np.array([h[1] for h in test])
    concepts, rng = [h[0] for h in test], np.random.default_rng(seed)
    aucs = {}
    for name, f in look.items():
        pic, pic_t = np.array([f(h[2]) for h in day]), np.array([f(h[2]) for h in test])
        aucs[name] = m24.own_vs_other(What().learn(sound, pic).match(sound_t, pic_t), concepts, rng)
        if name == "vision":  # контроль: те же удары, пары перемешаны
            shuffled = What().learn(sound, pic[rng.permutation(len(pic))])
            aucs["shuffled"] = m24.own_vs_other(shuffled.match(sound_t, pic_t), concepts, rng)
    res = m24.check(aucs, label)
    res.details["n"] = {"day": len(day), "test": len(test)}
    return res


LONG = (T.WHAT_PRIME_DAY_MINUTES, T.WHAT_PRIME_TEST_MINUTES)


def _one(seed):
    """2.4 и 2.4′ на одном сиде с мозгом из кэша (runs.brains) и одним зрением."""
    parent, see = brain(seed), grown(seed).see
    return what(parent, seed, see), what(parent, seed, see, LONG, m24.NAME_PRIME)


def run(cfg, ck, log_path):
    seeds = seeds_of(cfg)
    keys = ("2.4", "2.4′")
    todo = [s for s in seeds if not all(ck.done(f"{s}/{k}") for k in keys)]
    for seed, pair in zip(
        todo, per_seed(_one, todo, RUN), strict=True
    ):  # сиды параллельно (ZEP-79), итог из кэша (ZEP-107)
        for k, res in zip(keys, pair, strict=True):
            journal.append(log_path, cfg, seed, res.name, plain(res.metrics), res.passed)
            ck.finish(f"{seed}/{k}", res)
        print(f"seed {seed} 2.4, 2.4′: done", flush=True)
    summary, passed = {}, {}
    for k in keys:
        per = [ck.result(f"{s}/{k}") for s in seeds]
        agg = aggregate(per)
        print(agg, flush=True)
        passed[k] = agg.passed
        summary[k] = {
            "passed": agg.passed,
            "metrics": plain(agg.metrics),
            "per_criterion": plain(agg.details.get("per_criterion", {})),
            "auc": plain([{**r.details["auc"], **r.details["n"]} for r in per]),
        }
    if "results" in cfg.params:
        path = Path(ROOT) / cfg.params["results"]
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=1))
        tracking.artifact(path)
        print(f"→ {path}", flush=True)
    return passed
