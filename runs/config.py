"""Конфиг прогона (ZEP-2). Обязательные поля: сид, доза сна, стадия, версия кода.

Без любого из них прогон не стартует. Версия кода (git hash) берётся из репозитория
сама; если git недоступен (например, Kaggle без .git), её нужно передать в конфиге
или в переменной окружения MAGGOT_GIT_HASH. Незакоммиченные правки отмечаются «+dirty».
"""

import json
import os
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

REQUIRED = ("seed", "sleep_dose", "stage", "git_hash")
ROOT = str(Path(__file__).resolve().parent.parent)


class ConfigError(ValueError):
    pass


def git_hash(root=ROOT):
    env = os.environ.get("MAGGOT_GIT_HASH")
    if env:
        return env
    try:
        h = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return h + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


@dataclass
class RunConfig:
    name: str
    experiment: str  # что гонять: stage1 | ultrasound | v4 | confirm (runs/run.py, EXPERIMENTS)
    seed: object  # int или список сидов; у confirm — "sealed" (сиды из prereg/sealed.py)
    sleep_dose: float
    stage: int
    git_hash: str
    params: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


EXPERIMENTS = (
    "stage1",
    "ultrasound",
    "v4",
    "sb3",
    "womb_demo",
    "confirm",
    "birth",
    "binding",
    "nights",
    "vision",
    "agency",
    "what",
    "heavy",
    "words",
    "hands",
    "reach",
    "reach_prime",
    "voice",
    "dreams3d",
    "permanence",
)  # исполняет runs/run.py


def load(path_or_dict):
    raw = dict(path_or_dict) if isinstance(path_or_dict, dict) else json.loads(Path(path_or_dict).read_text())
    if raw.get("git_hash") in (None, "", "auto"):
        raw["git_hash"] = git_hash()
    missing = [k for k in REQUIRED if raw.get(k) is None]
    if missing:
        raise ConfigError(f"прогон не стартует: нет полей {missing}")
    if raw.get("experiment", "stage1") not in EXPERIMENTS:
        raise ConfigError(f"experiment: один из {EXPERIMENTS}")
    seeds = raw["seed"] if isinstance(raw["seed"], list) else [raw["seed"]]
    if raw.get("experiment") == "confirm":
        if raw["seed"] != "sealed":
            raise ConfigError('confirm: seed = "sealed", сиды берутся только из prereg/sealed.py')
    elif not seeds or not all(isinstance(s, int) for s in seeds):
        raise ConfigError("seed: целое или непустой список целых")
    if float(raw["sleep_dose"]) < 0:
        raise ConfigError("sleep_dose ≥ 0")
    known = {"name", "experiment", *REQUIRED, "params"}
    extra = set(raw) - known
    if extra:
        raise ConfigError(f"неизвестные поля {sorted(extra)}")
    return RunConfig(
        name=raw.get("name", "run"),
        experiment=raw.get("experiment", "stage1"),
        seed=raw["seed"],
        sleep_dose=float(raw["sleep_dose"]),
        stage=int(raw["stage"]),
        git_hash=raw["git_hash"],
        params=raw.get("params", {}),
    )


def seeds_of(cfg):
    """Сиды прогона списком."""
    return cfg.seed if isinstance(cfg.seed, list) else [cfg.seed]
