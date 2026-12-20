"""Единственная точка входа экспериментов (ZEP-38): python -m runs.run CONFIG [--out DIR] [--unseal].

Пишет: OUT/journal.csv (журнал), OUT/<name>.ckpt (чекпоинт), OUT/mlflow.db (MLflow, ZEP-43), печатает вердикты;
params.results в конфиге — куда положить сводку в results/ (stage1, ultrasound).
По умолчанию OUT = runs/out (в git не попадает); на Kaggle — /kaggle/working.

Эксперименты (runs/experiments/): stage1 (вехи + SEEKING), ultrasound (УЗИ), v4 (ночной организм),
sb3 (бейзлайны SB3 в утробе), womb_demo (кадры утробы), birth (веха 2.0 «рождение»), binding (веха 2.1 «связка граней»), nights (ночи после рождения), vision (веха 2.3 «зрение дозревает»), agency (веха 2.5 «это сделал я»), hands (2.5 на руках в 3D), reach (веха 2.7 «тянуться и брать»), reach_prime (2.7′ без забывания), voice (веха 2.8 «повтор криво-косо»), dreams3d (сны 3D-комнаты двумя глазами), permanence (веха 2.9 «постоянство объекта»), what (веха 2.4 «связка что»), heavy (веха 2.6 «тяжёлое бьёт сильнее»), words (веха 2.2 «первые слова» = H4),
confirm (пререгистрация, запечатанные сиды, только с --unseal).
"""

import argparse
import json
import sys
from functools import partial
from pathlib import Path

from runs import tracking
from runs.checkpoint import Checkpoint
from runs.config import ROOT, load
from runs.experiments import (
    agency,
    binding,
    birth,
    confirm,
    dreams3d,
    hands,
    heavy,
    nights,
    permanence,
    reach,
    sb3,
    scans,
    stage1,
    v4,
    vision,
    voice,
    what,
    womb_demo,
    words,
)

EXPERIMENTS = {
    "stage1": stage1.run,
    "ultrasound": scans.run,
    "v4": v4.run,
    "sb3": sb3.run,
    "womb_demo": womb_demo.run,
    "confirm": confirm.run,
    "birth": birth.run,
    "binding": binding.run,
    "nights": nights.run,
    "vision": vision.run,
    "agency": agency.run,
    "hands": hands.run,
    "reach": reach.run,
    "reach_prime": reach.run_prime,
    "voice": voice.run,
    "dreams3d": dreams3d.run,
    "permanence": permanence.run,
    "what": what.run,
    "heavy": heavy.run,
    "words": words.run,
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--out", default=str(Path(ROOT) / "runs" / "out"))
    ap.add_argument("--unseal", action="store_true", help="открыть запечатанные сиды (только confirm)")
    a = ap.parse_args(argv)
    cfg = load(a.config)
    print("run", json.dumps(cfg.to_dict(), ensure_ascii=False), flush=True)
    ck = Checkpoint(str(Path(a.out) / f"{cfg.name}.ckpt"))
    fn = EXPERIMENTS[cfg.experiment]
    if cfg.experiment == "confirm":
        fn = partial(fn, allowed=a.unseal)
    with tracking.track(cfg, a.out):  # MLflow (ZEP-43): OUT/mlflow.db
        verdicts = fn(cfg, ck, str(Path(a.out) / "journal.csv"))
        ck.tick(force=True)
        tracking.verdicts(verdicts)
        tracking.artifact(ck.path, "checkpoint")
    return 0 if all(verdicts.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
