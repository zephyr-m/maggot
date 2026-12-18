"""Ствол (1.C) на вехах 1.1–1.3 по 3 отложенным сидам → results/trunk_stage1.json.

    python experiments/trunk_stage1.py     # ~30 с на CPU
"""
import copy
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from milestones import m1_1_habituation as m11, m1_2_bateson as m12, m1_3_violation as m13, suite  # noqa: E402
from trunk import Trunk, womb  # noqa: E402

_cache = {}


def trained(seed):
    if seed not in _cache:
        _cache[seed] = Trunk(seed).fit(womb.womb_clips(seed))
    return copy.deepcopy(_cache[seed])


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
                            ("1.3", m13.check, dict(make_model=trained))]:
        r = suite.run(check, **kw)
        print(r)
        out[name] = {"passed": r.passed, "metrics": plain(r.metrics),
                     "per_criterion": plain(r.details.get("per_criterion", {}))}
    path = os.path.join(os.path.dirname(__file__), "..", "results", "trunk_stage1.json")
    with open(path, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
