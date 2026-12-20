"""Сны 3D-комнаты (ZEP-116, решение Zephyr 20.12): python -m runs.run runs/dreams3d.json.

День в 3D-комнате двумя глазами (ultrasound.dreams.room_day: эпизоды со сканами, глаза следят за
первым предметом), ночью подсознание (heads.subconscious.Dreamer) учит образ дня и снит из него.
Итог — лист снов сида results/dreams3d_<сид>.png (день / сны / контроль, оба глаза рядом) и
realism_auc в results/dreams3d.json. Это УЗИ: смотрим, порога нет.
"""

import json
from pathlib import Path

import numpy as np

from runs import journal
from runs.brains import RUN, per_seed
from runs.config import ROOT, seeds_of
from ultrasound import dreams

DPI = 160  # лист крупно: кадры 64×64 видно


def _one(seed):
    kid = dreams.room_day(seed)
    return dreams.room_scan(kid, np.random.default_rng(seed + 1))


def run(cfg, _ck, log_path):
    seeds = seeds_of(cfg)
    out = Path(ROOT) / cfg.params["results"]
    summary = {}
    for seed, (metrics, rows) in zip(seeds, per_seed(_one, seeds, RUN), strict=True):
        journal.append(log_path, cfg, seed, "dreams3d", metrics, True)
        dreams.sheet(out.with_name(f"{out.stem}_{seed}.png"), rows, dpi=DPI)
        summary[str(seed)] = metrics
        print(f"seed {seed} dreams3d: {metrics}", flush=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    return {"dreams3d": True}
