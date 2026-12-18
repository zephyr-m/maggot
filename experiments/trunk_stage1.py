"""Ствол (1.C), первая голова (1.E) и сон (1.F) на вехах 1.1–1.4 и С1–С4 по 3 отложенным сидам → results/trunk_stage1.json.

    python experiments/trunk_stage1.py     # ~2 мин на CPU
"""
import copy
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from milestones import (m1_1_habituation as m11, m1_2_bateson as m12, m1_3_violation as m13,  # noqa: E402
                        m1_4_calibration as m14, sleep, suite)
from trunk import Trunk, womb  # noqa: E402
from trunk.head import ConfidenceHead, calibration_inputs, scenes  # noqa: E402
from trunk.sleep import make_sleeper  # noqa: E402

_cache = {}


def trained(seed):
    if seed not in _cache:
        _cache[seed] = Trunk(seed).fit(womb.womb_clips(seed))
    return copy.deepcopy(_cache[seed])


def calibration(seed):
    t = trained(seed)
    fit_clips, test_clips = scenes(seed)
    head = ConfidenceHead().fit(t, fit_clips)
    p, logits, err = calibration_inputs(t, head, test_clips)
    return m14.check(p, logits, err, seed, tau=head.tau)


def plain(x):
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def main():
    out = {}
    for name, check, kw in [("1.1", m11.check, dict(make_model=trained)),
                            ("1.2", m12.check, dict(make_encoder=trained)),
                            ("1.3", m13.check, dict(make_model=trained)),
                            ("1.4", lambda seed: calibration(seed), {})]:
        r = suite.run(check, **kw)
        print(r)
        out[name] = {"passed": r.passed, "metrics": plain(r.metrics),
                     "per_criterion": plain(r.details.get("per_criterion", {}))}
    for name, r in sleep.run_suite(make_sleeper).items():
        print(r)
        out[name] = {"passed": r.passed, "metrics": plain(r.metrics),
                     "per_criterion": plain(r.details.get("per_criterion", {}))}
    path = os.path.join(os.path.dirname(__file__), "..", "results", "trunk_stage1.json")
    with open(path, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
