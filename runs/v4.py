"""Эксперимент v4: ночной организм тем же сидом (критерий готовности стадии 0, ZEP-4).

1) Тот же сид → те же цифры: два прогона подряд должны совпасть до бита.
2) Расхождение с ночными цифрами из results/ (другая машина и версии библиотек)
   пишется в журнал как сведение, вердикт от него не зависит.

Архивные скрипты (experiments/organism.py, report.py, заморожены — ZEP-39) пишут
в ../results рядом с собой. Поэтому прогон копирует их во временную папку и
читает сводку оттуда: results/ в репозитории не трогается.
"""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from runs import journal
from runs.config import ROOT, seeds_of

REF = Path(ROOT) / "results" / "v4_organism_summary.json"


def organism(seeds):
    """Прогнать organism.py + report.py в своей папке; вернуть сводку."""
    with tempfile.TemporaryDirectory() as tmp:
        exp = Path(tmp) / "experiments"
        exp.mkdir()
        (Path(tmp) / "results").mkdir()
        for f in ("organism.py", "report.py"):
            shutil.copy(Path(ROOT) / "experiments" / f, exp / f)
        subprocess.run([sys.executable, str(exp / "organism.py"), *map(str, seeds)], check=True, cwd=tmp)
        subprocess.run(
            [sys.executable, str(exp / "report.py")], check=True, stdout=subprocess.DEVNULL, cwd=tmp
        )
        return json.loads((Path(tmp) / "results" / REF.name).read_text())


def diffs(a, b):
    return {
        f"{k} / {m}": abs(float(a[k][m]) - float(v))
        for k in b
        for m, v in b[k].items()
        if k in a and m in a[k] and "nan" not in (v, a[k][m])
    }


def run(cfg, ck, log_path):
    seeds = seeds_of(cfg)
    ref = json.loads(REF.read_text())
    for unit in ("v4/a", "v4/b"):
        if not ck.done(unit):
            ck.finish(unit, organism(seeds))
    a, b = ck.result("v4/a"), ck.result("v4/b")
    same = a == b
    night = diffs(a, ref)
    worst = max(night, key=night.get)
    big = {k: round(v, 3) for k, v in sorted(night.items(), key=lambda kv: -kv[1]) if v > 0.005}
    journal.append(log_path, cfg, seeds, "v4 deterministic", {"identical_runs": same}, same)
    journal.append(
        log_path,
        cfg,
        seeds,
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
