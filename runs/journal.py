"""Журнал прогонов (ZEP-4): все прогоны в одной таблице CSV.

Строка = одна веха на одном сиде: время, имя прогона, сид, доза сна, стадия,
git hash, веха, цифры (JSON), вердикт. Та же строка уходит в MLflow (runs.tracking.row).
"""

import csv
import json
import time
from pathlib import Path

from runs import tracking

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
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    fields = {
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
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerow(fields)
    tracking.row(fields, metrics, passed)


def read(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))
