"""Ровно версии из uv.lock (ZEP-112): lock совпадает с pyproject.toml, старых requirements нет."""

import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_lock_matches_pyproject():
    done = subprocess.run(["uv", "lock", "--check"], cwd=ROOT, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr


def test_one_place_for_dependencies():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert set(project["dependency-groups"]) == {"gpu", "heavy", "lint", "mother", "remote"}
    assert not list(ROOT.glob("requirements*.txt"))  # список пакетов — только pyproject.toml
