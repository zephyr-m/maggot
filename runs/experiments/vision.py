"""Веха 2.3 «зрение дозревает» (питч «первые месяцы», шаг 1, Г1, Г5): python -m runs.run runs/vision.json.

Зрение (heads/vision.py) учится без учителя на потоке дня: VISION_DAY_MINUTES минут сцен мира и
VISION_MOBILE_DAYS дней в кроватке с мобилем (worlds/postnatal/mobile.py), у каждого дня своя
игрушка из 22. Своё зрение — мобиль качает своя ножка; второе — те же игрушки, но мобиль спаренный
(такты толчков своего дня, ножка не при чём). Зонд — 22 понятия на видимых кадрах сцен с одним
предметом: учится на дне зрения, проверяется на отложенном дне. Соперники — глаза эталона, пиксели.
"""

import json
from pathlib import Path

import numpy as np

from heads.vision import Vision, visible
from milestones import thresholds as T
from milestones.seeds import aggregate
from milestones.stage2 import m2_3_vision as m23
from runs import journal, tracking
from runs.brains import RUN, brain, per_seed
from runs.config import ROOT, seeds_of
from runs.experiments.stage1 import plain
from worlds.postnatal import life, mobile
from worlds.postnatal.concepts import CONCEPTS
from worlds.postnatal.world import FPS


def _seed(seed, k):
    return seed * 10 + k  # дни мира свои у каждой вехи: 2.0 — 0…2, 8, 9; 2.1 — 5, 7; 2.3 — 3, 4


def _single(scenes):
    """Видимые кадры сцен с одним предметом и их понятия: (кадры 16×16 эталона, чёткие 64×64, понятия)."""
    xs, hs, ys = [], [], []
    for sc in scenes:
        if len(sc.concepts) == 1:
            seen = np.array([visible(f) for f in sc.frames])
            xs.append(sc.frames[seen])
            hs.append(sc.sharp[seen])
            ys += [sc.concepts[0]] * int(seen.sum())
    return np.concatenate(xs), np.concatenate(hs), np.array(ys)


def _cribs(seed):
    """Дни с мобилем: свой (ножка качает) и спаренный (такты толчков своего дня), игрушки те же."""
    n, names = round(T.VISION_MOBILE_SECONDS * FPS), sorted(CONCEPTS)
    own, yoked = [], []
    for j in range(T.VISION_MOBILE_DAYS):
        toy = names[j % len(names)]
        tied = mobile.day(seed * 100 + j, n, concept=toy)
        own.append(tied["sharp"])  # глаза сознания видят чёткий кадр (ZEP-96)
        yoked.append(mobile.day(seed * 100 + 50 + j, n, yoked=tied["pushed"], concept=toy)["sharp"])
    return np.concatenate(own), np.concatenate(yoked)


def _day(seed):
    return life.scenes(_seed(seed, 3), T.VISION_DAY_MINUTES)


def grown(seed, crib=None, day=None):
    """Зрение сида после дня мира и дней с мобилем (свой мобиль, если crib не дан)."""
    day = _day(seed) if day is None else day
    crib = _cribs(seed)[0] if crib is None else crib
    return Vision(seed).learn(np.concatenate([*(sc.sharp for sc in day), crib]))


def vision(parent, seed):
    """Веха 2.3 на одном сиде: parent — родительская метакогниция при рождении (её глаза)."""
    day = _day(seed)
    own, yoked = _cribs(seed)
    x, h, y = _single(day)
    xt, ht, yt = _single(life.scenes(_seed(seed, 4), T.VISION_TEST_MINUTES))
    flat = lambda f: f.reshape(len(f), -1).astype(float)  # noqa: E731
    acc = {  # эталон видит 16×16, пиксели и зрение — тот же чёткий кадр 64×64
        "pixels": m23.probe(flat(h), y, flat(ht), yt),
        "eyes": m23.probe(parent.space.infer(flat(x))[0], y, parent.space.infer(flat(xt))[0], yt),
    }
    for name, crib in (("vision", own), ("vision_yoked", yoked)):
        see = grown(seed, crib, day).see
        acc[name] = m23.probe(see(h), y, see(ht), yt)
    return m23.check(acc)


def _one(seed):
    """2.3 на одном сиде с мозгом из кэша (runs.brains)."""
    return vision(brain(seed), seed)


def run(cfg, ck, log_path):
    seeds = seeds_of(cfg)
    todo = [s for s in seeds if not ck.done(f"{s}/2.3")]
    for seed, res in zip(
        todo, per_seed(_one, todo, RUN), strict=True
    ):  # сиды параллельно (ZEP-79), итог из кэша (ZEP-107)
        journal.append(log_path, cfg, seed, res.name, plain(res.metrics), res.passed)
        ck.finish(f"{seed}/2.3", res)
        print(f"seed {seed} 2.3: done", flush=True)
    per = [ck.result(f"{s}/2.3") for s in seeds]
    agg = aggregate(per)
    print(agg, flush=True)
    summary = {
        "2.3": {
            "passed": agg.passed,
            "metrics": plain(agg.metrics),
            "per_criterion": plain(agg.details.get("per_criterion", {})),
            "acc_pp": plain([r.details["acc_pp"] for r in per]),
        }
    }
    if "results" in cfg.params:
        path = Path(ROOT) / cfg.params["results"]
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=1))
        tracking.artifact(path)
        print(f"→ {path}", flush=True)
    return {"2.3": agg.passed}
