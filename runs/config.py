"""Конфиг прогона (ZEP-2). Обязательные поля: сид, доза сна, стадия, версия кода.

Без любого из них прогон не стартует. Версия кода (git hash) берётся из репозитория
сама; если git недоступен (например, Kaggle без .git), её нужно передать в конфиге
или в переменной окружения MAGGOT_GIT_HASH. Незакоммиченные правки отмечаются «+dirty».
"""

import json
import os
import subprocess
from dataclasses import asdict, dataclass, field

REQUIRED = ("seed", "sleep_dose", "stage", "git_hash")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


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
    experiment: str  # что гонять: stage1 | v4
    seed: object  # int или список сидов
    sleep_dose: float
    stage: int
    git_hash: str
    params: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


def load(path_or_dict):
    raw = dict(path_or_dict) if isinstance(path_or_dict, dict) else json.load(open(path_or_dict))
    if raw.get("git_hash") in (None, "", "auto"):
        raw["git_hash"] = git_hash()
    missing = [k for k in REQUIRED if raw.get(k) is None]
    if missing:
        raise ConfigError(f"прогон не стартует: нет полей {missing}")
    seeds = raw["seed"] if isinstance(raw["seed"], list) else [raw["seed"]]
    if not seeds or not all(isinstance(s, int) for s in seeds):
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
