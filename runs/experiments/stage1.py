"""Эксперимент stage1: места голов на 4 нед (1.0, ZEP-63), родительская метакогниция при рождении
на вехах 1.1–1.4 и С1–С4, почкование (1.5, ZEP-17, runs/experiments/budding.py), плюс SEEKING (ZEP-38).

Единственный путь получить results/parent_stage1.json: params.results в конфиге
(runs/stage1.json). Сводка — та же агрегация по сидам, что и вердикт прогона;
по ней же считается ментальный возраст.
"""

import copy
import json
from functools import partial
from pathlib import Path

from heads.meta import ConfidenceHead, calibration_inputs
from heads.nest import NEST_WEEK, Nest
from milestones import mental_age
from milestones.seeds import aggregate
from milestones.stage1 import m1_0_nest as m10
from milestones.stage1 import m1_1_habituation as m11
from milestones.stage1 import m1_2_bateson as m12
from milestones.stage1 import m1_3_violation as m13
from milestones.stage1 import m1_4_calibration as m14
from milestones.stage1 import sleep
from parent import seeking
from parent.gestation import gestate, heldout_womb, womb_of
from parent.mind import Cycle
from parent.seeking import Seeking
from parent.sleep import SleepingParent
from runs import journal, tracking
from runs.brains import brain, grow
from runs.config import ROOT, seeds_of
from runs.experiments.budding import budding


def plain(x):
    """Цифры в JSON: numpy → python, рекурсивно."""
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return x.item() if hasattr(x, "item") else x


def calibration(parent, seed):
    fit_clips, test_clips = heldout_womb(seed)
    head = ConfidenceHead().fit(parent, fit_clips)
    return m14.check(*calibration_inputs(parent, head, test_clips), seed, tau=head.tau)


NEST_CLIPS = 10  # клипов отложенной утробы, которые такт проживает с местами и без них


def nest(seed, clips):
    """Веха 1.0: родительская метакогниция на 4 нед, метакогниция на ней; такт на отложенной утробе
    с местами (heads.nest.Nest) и без них (только метакогниция). Места молчат, основа та же."""
    ((week, parent),) = gestate(seed, clips, weeks=(NEST_WEEK,))
    fit_clips, test_clips = heldout_womb(seed)
    parent.seeking = Seeking(parent.tau(fit_clips))
    meta = ConfidenceHead().fit(parent, fit_clips)
    lives = {}
    for name, heads in (("with", Nest(parent, meta, seed=seed)), ("without", meta)):
        t = copy.deepcopy(parent)
        cycle = Cycle(t, heads)
        said = [s for c in test_clips[:NEST_CLIPS] for _, s in cycle.live(c) if s is not None]
        lives[name] = t.fingerprint(), said
    (fp_with, with_), (fp_without, without) = lives["with"], lives["without"]
    places = [list(s["places"].values()) for s in with_]
    p_with, p_without = ([s["confidence"] for s in v] for v in (with_, without))
    return m10.check(places, fp_with, fp_without, p_with, p_without, week)


def _copy(parent, _seed=None):
    return copy.deepcopy(parent)


def units(parent, seed, dose, clips):
    """Вехи одного сида: имя → (что запустить). Каждый получает свою копию родительской метакогниции;
    1.0 растит свою, на 4 нед, из того же опыта утробы clips."""
    mk = partial(_copy, parent)
    return {
        "1.0": partial(nest, seed, clips),
        "1.1": partial(m11.check, mk, seed),
        "1.2": partial(m12.check, mk, seed),
        "1.3": partial(m13.check, mk, seed),
        "1.4": partial(calibration, mk(), seed),
        "1.5": partial(budding, parent, seed),
        "sleep": partial(sleep.run_one_seed, partial(_sleeper, parent), seed, dose=dose),
    }


def _sleeper(parent, seed):
    return SleepingParent(copy.deepcopy(parent), seed)


def _results(res):
    return res.values() if isinstance(res, dict) else [res]


def run(cfg, ck, log_path):
    per = {}
    kw = {"channels": tuple(cfg.params["channels"])} if "channels" in cfg.params else {}
    grow(seeds_of(cfg), kw.get("channels"))  # мозги сидов параллельно и в кэш (ZEP-79)
    for seed in seeds_of(cfg):
        clips = womb_of(seed, **kw)
        parent = ck.blob(f"parent/{seed}", partial(brain, seed, kw.get("channels")))
        for name, fn in units(parent, seed, cfg.sleep_dose, clips).items():
            unit = f"{seed}/{name}"
            if not ck.done(unit):
                res = fn()
                for r in _results(res):
                    journal.append(log_path, cfg, seed, r.name, plain(r.metrics), r.passed)
                ck.finish(unit, res)
            for r in _results(ck.result(unit)):
                per.setdefault(r.name, []).append(r)
            print(f"seed {seed} {name}: done", flush=True)
        unit = f"{seed}/seeking"  # влечение SEEKING на отложенной утробе: сведение, без порога
        if not ck.done(unit):
            sig = seeking.look(copy.deepcopy(parent), heldout_womb(seed)[1])
            journal.append(log_path, cfg, seed, "SEEKING", sig, None)
            ck.finish(unit, sig)
    summary = {}
    for name, rs in per.items():
        extra = ("gain_pp",) if name.startswith("S1") else ()
        agg = aggregate(rs, require_mean_minus_std_positive=extra)
        print(agg, flush=True)
        summary[name.split()[0]] = {
            "passed": agg.passed,
            "metrics": plain(agg.metrics),
            "per_criterion": plain(agg.details.get("per_criterion", {})),
        }
    if "results" in cfg.params:
        path = Path(ROOT) / cfg.params["results"]
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=1))
        tracking.artifact(path)
        print(f"→ {path}", flush=True)
    print(mental_age.fmt(mental_age.gestation(summary), "нед", "📅 срок от зачатия"), flush=True)
    print(mental_age.fmt(mental_age.mental_age(summary)), flush=True)
    return {k: v["passed"] for k, v in summary.items()}
