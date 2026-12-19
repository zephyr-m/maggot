"""Веха 2.1 «связка граней» (ZEP-22, питч рождения, шаг 5): python -m runs.run runs/binding.json.

Родительская метакогниция рождается на 38 нед (та же, что у вех стадии 1); её глаза (space)
дают латенты картинки и не учатся. Голова связки (heads.binding) живёт BIND_DAY_MINUTES минут
сцен мира и учится ждать звук по смене картинки и формы. Зонд — отложенные сцены со звуком
удара: звук в такт против звука, сдвинутого во времени на случайные кадры (свой сдвиг на сцену).
"""

import json
from pathlib import Path

import numpy as np

from heads.binding import Binding, facets
from milestones import thresholds as T
from milestones.metrics import auc
from milestones.seeds import aggregate
from milestones.stage2 import m2_1_binding as m21
from runs import journal, tracking
from runs.brains import brain, per_seed
from runs.config import ROOT, seeds_of
from runs.experiments.stage1 import plain
from worlds.postnatal import life

LOUD = 100.0  # импульс удара, который слышно отчётливо: сцены зонда — с таким ударом
SHIFT = 4  # сдвиг звука не меньше SHIFT кадров с обеих сторон


def _seed(seed, k):
    return seed * 10 + k  # дни мира свои у каждой вехи: 2.0 берёт k = 0…2, 8, 9


def _probe(head, test):
    """AUC «в такт против сдвинутого» для каждой пары: одни и те же сдвиги у всех голов."""
    pos, neg = {k: [] for k in m21.PAIRS}, {k: [] for k in m21.PAIRS}
    for feats, sound, shift in test:
        for k, (a, b) in head.sync(feats, sound, shift).items():
            pos[k].append(a)
            neg[k].append(b)
    y = np.r_[np.ones(len(test)), np.zeros(len(test))]
    return {k: auc(np.r_[pos[k], neg[k]], y) for k in m21.PAIRS}


def binding(parent, seed):
    """Веха 2.1 на одном сиде: parent — родительская метакогниция при рождении."""
    day = [(facets(parent, sc), sc.sound) for sc in life.scenes(_seed(seed, 5), T.BIND_DAY_MINUTES)]
    rng = np.random.default_rng(seed)
    test = [
        (facets(parent, sc), sc.sound, int(rng.integers(SHIFT, len(sc.sound) - SHIFT)))
        for sc in life.scenes(_seed(seed, 7), T.BIND_TEST_MINUTES)
        if any(imp > LOUD for _, imp, _, _ in sc.hits)
    ]
    dims = {f: x.shape[1] for f, x in day[0][0].items()}
    head, control = Binding(dims), Binding(dims, seed=seed)
    for feats, sound in day:
        head.learn(feats, sound)
    res = m21.check(_probe(head, test), _probe(control, test))
    res.details["n_test"] = len(test)
    return res


def _one(seed):
    """2.1 на одном сиде с мозгом из кэша (runs.brains)."""
    return binding(brain(seed), seed)


def run(cfg, ck, log_path):
    seeds = seeds_of(cfg)
    todo = [s for s in seeds if not ck.done(f"{s}/2.1")]
    for seed, res in zip(todo, per_seed(_one, todo), strict=True):  # сиды параллельно (ZEP-79)
        journal.append(log_path, cfg, seed, res.name, plain(res.metrics), res.passed)
        ck.finish(f"{seed}/2.1", res)
        print(f"seed {seed} 2.1: done", flush=True)
    per = [ck.result(f"{s}/2.1") for s in seeds]
    agg = aggregate(per)
    print(agg, flush=True)
    summary = {
        "2.1": {
            "passed": agg.passed,
            "metrics": plain(agg.metrics),
            "per_criterion": plain(agg.details.get("per_criterion", {})),
            "auc": plain([{k: r.details[k] for k in ("trained", "untrained", "n_test")} for r in per]),
        }
    }
    if "results" in cfg.params:
        path = Path(ROOT) / cfg.params["results"]
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=1))
        tracking.artifact(path)
        print(f"→ {path}", flush=True)
    return {"2.1": agg.passed}
