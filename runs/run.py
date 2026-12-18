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
from runs import journal  # noqa: E402
from runs.checkpoint import Checkpoint  # noqa: E402
from runs.config import ROOT, load  # noqa: E402


def _seeds(cfg):
    return cfg.seed if isinstance(cfg.seed, list) else [cfg.seed]


def _plain(m):
    return {k: (float(v) if not isinstance(v, (list, dict)) else v) for k, v in m.items()}


def run_stage1(cfg, ck, log_path):
    from milestones import (m1_1_habituation as m11, m1_2_bateson as m12, m1_3_violation as m13,
                            m1_4_calibration as m14, sleep)
    from milestones.seeds import aggregate
    from trunk import Trunk, womb
    from trunk.head import ConfidenceHead, calibration_inputs, scenes
    from trunk.sleep import SleepingTrunk

    def calib(seed, t):
        fit_clips, test_clips = scenes(seed)
        head = ConfidenceHead().fit(t, fit_clips)
        return m14.check(*calibration_inputs(t, head, test_clips), seed, tau=head.tau)

    per = {}
    for seed in _seeds(cfg):
        trunk = ck.blob(f"trunk/{seed}", lambda: Trunk(seed).fit(womb.womb_clips(seed)))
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
                for r in (res.values() if isinstance(res, dict) else [res]):
                    journal.append(log_path, cfg, seed, r.name, _plain(r.metrics), r.passed)
                ck.finish(unit, res)
            res = ck.result(unit)
            for r in (res.values() if isinstance(res, dict) else [res]):
                per.setdefault(r.name, []).append(r)
            print(f"seed {seed} {name}: done", flush=True)
    verdicts = {}
    for name, rs in per.items():
        extra = ("gain_pp",) if name.startswith("S1") else ()
        agg = aggregate(rs, require_mean_minus_std_positive=extra)
        verdicts[name] = agg.passed
        print(agg, flush=True)
    return verdicts


def run_v4(cfg, ck, log_path, tol=0.0015):
    """Ночной тест v4 тем же сидом: цифры должны совпасть с results/v4_organism_summary.json."""
    ref_path = os.path.join(ROOT, "results", "v4_organism_summary.json")
    ref = json.load(open(ref_path))
    if not ck.done("v4"):
        exp = os.path.join(ROOT, "experiments")
        subprocess.run([sys.executable, os.path.join(exp, "organism.py"), *map(str, _seeds(cfg))], check=True)
        subprocess.run([sys.executable, os.path.join(exp, "report.py")], check=True, stdout=subprocess.DEVNULL)
        new = json.load(open(ref_path))
        with open(ref_path, "w") as f:                  # эталон в репозитории не трогаем
            json.dump(ref, f, ensure_ascii=False, indent=1)
        ck.finish("v4", new)
    new = ck.result("v4")
    diffs = {f"{a} / {k}": abs(float(new[a][k]) - float(v)) for a in ref for k, v in ref[a].items()
             if v not in ("nan",) and a in new and k in new[a]}
    worst = max(diffs, key=diffs.get)
    ok = diffs[worst] <= tol
    journal.append(log_path, cfg, _seeds(cfg), "v4 reproduce", {"max_abs_diff": diffs[worst], "where": worst}, ok)
    print(f"v4: max |Δ| = {diffs[worst]:.4f} ({worst}) → {'совпало' if ok else 'НЕ совпало'}", flush=True)
    return {"v4 reproduce": ok}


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
