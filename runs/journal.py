"""Журнал прогонов (ZEP-4): все прогоны в одной таблице CSV.

Строка = одна веха на одном сиде: время, имя прогона, сид, доза сна, стадия,
git hash, веха, цифры (JSON), вердикт.
"""

import csv
import json
import os
import time

FIELDS = (
    "time",
    "run",
    "experiment",
    "seed",
    "sleep_dose",
    "stage",
    "git_hash",
    "milestone",
    "metrics",
    "passed",
)


def append(path, cfg, seed, milestone, metrics, passed):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerow(
            {
                "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "run": cfg.name,
                "experiment": cfg.experiment,
                "seed": seed,
                "sleep_dose": cfg.sleep_dose,
                "stage": cfg.stage,
                "git_hash": cfg.git_hash,
                "milestone": milestone,
                "metrics": json.dumps(metrics, ensure_ascii=False, default=float),
                "passed": passed,
            }
        )


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))
