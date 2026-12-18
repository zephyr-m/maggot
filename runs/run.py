"""Один прогон по конфигу: python -m runs.run CONFIG [--out DIR].

Пишет: OUT/journal.csv (журнал), OUT/<name>.ckpt (чекпоинт), печатает вердикты.
По умолчанию OUT = runs/out (в git не попадает); на Kaggle — /kaggle/working.
"""

import argparse
import copy
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from runs import journal
from runs.checkpoint import Checkpoint
from runs.config import ROOT, load


def _seeds(cfg):
    return cfg.seed if isinstance(cfg.seed, list) else [cfg.seed]


def _plain(m):
    return {k: (float(v) if not isinstance(v, (list, dict)) else v) for k, v in m.items()}


def run_stage1(cfg, ck, log_path):
    from milestones import (
        m1_1_habituation as m11,
    )
    from milestones import (
        m1_2_bateson as m12,
    )
    from milestones import (
        m1_3_violation as m13,
    )
    from milestones import (
        m1_4_calibration as m14,
    )
    from milestones import (
        sleep,
    )
    from milestones.seeds import aggregate
    from trunk import seeking
    from trunk.gestation import born, heldout_womb
    from trunk.head import ConfidenceHead, calibration_inputs
    from trunk.sleep import SleepingTrunk
    from worlds import womb

    def calib(seed, t):
        fit_clips, test_clips = heldout_womb(seed)
        head = ConfidenceHead().fit(t, fit_clips)
        return m14.check(*calibration_inputs(t, head, test_clips), seed, tau=head.tau)

    per = {}
    for seed in _seeds(cfg):
        kw = {"channels": tuple(cfg.params["channels"])} if "channels" in cfg.params else {}
        trunk = ck.blob(f"trunk/{seed}", lambda: born(seed, womb.womb_clips(seed, **kw)))
        mk = lambda s: copy.deepcopy(trunk)  # noqa: E731
        units = {
            "1.1": lambda: m11.check(mk, seed),
            "1.2": lambda: m12.check(mk, seed),
            "1.3": lambda: m13.check(mk, seed),
            "1.4": lambda: calib(seed, mk(seed)),
            "sleep": lambda: sleep.run_one_seed(lambda s: SleepingTrunk(mk(s), s), seed, dose=cfg.sleep_dose),
        }
        for name, fn in units.items():
            unit = f"{seed}/{name}"
            if not ck.done(unit):
                res = fn()
                for r in res.values() if isinstance(res, dict) else [res]:
                    journal.append(log_path, cfg, seed, r.name, _plain(r.metrics), r.passed)
                ck.finish(unit, res)
            res = ck.result(unit)
            for r in res.values() if isinstance(res, dict) else [res]:
                per.setdefault(r.name, []).append(r)
            print(f"seed {seed} {name}: done", flush=True)
        unit = f"{seed}/seeking"  # влечение SEEKING на отложенной утробе: сведение, без порога
        if not ck.done(unit):
            sig = seeking.look(mk(seed), heldout_womb(seed)[1])
            journal.append(log_path, cfg, seed, "SEEKING", sig, None)
            ck.finish(unit, sig)
    verdicts = {}
    for name, rs in per.items():
        extra = ("gain_pp",) if name.startswith("S1") else ()
        agg = aggregate(rs, require_mean_minus_std_positive=extra)
        verdicts[name] = agg.passed
        print(agg, flush=True)
    return verdicts


def _organism(cfg, out_dir):
    """Прогнать organism.py + report.py; вернуть сводку, не трогая эталон в results/."""
    ref_path = os.path.join(ROOT, "results", "v4_organism_summary.json")
    keep = open(ref_path).read()
    exp = os.path.join(ROOT, "experiments")
    try:
        subprocess.run([sys.executable, os.path.join(exp, "organism.py"), *map(str, _seeds(cfg))], check=True)
        subprocess.run(
            [sys.executable, os.path.join(exp, "report.py")], check=True, stdout=subprocess.DEVNULL
        )
        return json.load(open(ref_path))
    finally:
        with open(ref_path, "w") as f:  # эталон в репозитории не трогаем
            f.write(keep)


def _diffs(a, b):
    return {
        f"{k} / {m}": abs(float(a[k][m]) - float(v))
        for k in b
        for m, v in b[k].items()
        if k in a and m in a[k] and "nan" not in (v, a[k][m])
    }


def run_v4(cfg, ck, log_path):
    """Ночной тест v4 тем же сидом (критерий готовности стадии 0).

    1) Тот же сид → те же цифры: два прогона подряд должны совпасть до бита.
    2) Расхождение с ночными цифрами из results/ (другая машина и версии библиотек)
       пишется в журнал как сведение, вердикт от него не зависит.
    """
    ref = json.load(open(os.path.join(ROOT, "results", "v4_organism_summary.json")))
    for unit in ("v4/a", "v4/b"):
        if not ck.done(unit):
            ck.finish(unit, _organism(cfg, os.path.dirname(log_path)))
    a, b = ck.result("v4/a"), ck.result("v4/b")
    same = a == b
    night = _diffs(a, ref)
    worst = max(night, key=night.get)
    big = {k: round(v, 3) for k, v in sorted(night.items(), key=lambda kv: -kv[1]) if v > 0.005}
    journal.append(log_path, cfg, _seeds(cfg), "v4 deterministic", {"identical_runs": same}, same)
    journal.append(
        log_path,
        cfg,
        _seeds(cfg),
        "v4 vs night",
        {"max_abs_diff": night[worst], "where": worst, "over_0.005": big},
        None,
    )
    print(
        f"v4: два прогона {'совпали до бита' if same else 'РАЗОШЛИСЬ'}; "
        f"с ночными цифрами max |Δ| = {night[worst]:.3f} ({worst})",
        flush=True,
    )
    for k, v in big.items():
        print(f"   |Δ| {v:.3f}  {k}", flush=True)
    return {"v4 deterministic": same}


EXPERIMENTS = {"stage1": run_stage1, "v4": run_v4}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "out"))
    a = ap.parse_args(argv)
    cfg = load(a.config)
    print("run", json.dumps(cfg.to_dict(), ensure_ascii=False), flush=True)
    ck = Checkpoint(os.path.join(a.out, f"{cfg.name}.ckpt"))
    verdicts = EXPERIMENTS[cfg.experiment](cfg, ck, os.path.join(a.out, "journal.csv"))
    ck.tick(force=True)
    return 0 if all(verdicts.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
