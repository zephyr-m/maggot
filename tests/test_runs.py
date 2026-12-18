"""Конфиг прогона, журнал и чекпоинты (ZEP-2..4)."""

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from milestones.thresholds import HELDOUT_SEEDS
from runs import journal, run
from runs.checkpoint import Checkpoint
from runs.config import EXPERIMENTS, ConfigError, load
from runs.experiments import confirm

BASE = {"name": "t", "experiment": "stage1", "seed": 1001, "sleep_dose": 1.0, "stage": 1, "git_hash": "abc"}


@pytest.mark.parametrize("field", ["seed", "sleep_dose", "stage"])
def test_config_refuses_without_required(field):
    raw = dict(BASE)
    del raw[field]
    with pytest.raises(ConfigError):
        load(raw)


def test_config_git_hash_auto_and_typos(monkeypatch):
    cfg = load(dict(BASE, git_hash="auto"))
    assert cfg.git_hash and len(cfg.git_hash) >= 40
    with pytest.raises(ConfigError):
        load(dict(BASE, sleep_dos=1.0))  # опечатка не проходит молча
    import runs.config as rc

    monkeypatch.setattr(rc, "git_hash", lambda: None)  # нет git и нет хеша в конфиге
    with pytest.raises(ConfigError):
        rc.load(dict(BASE, git_hash="auto"))


def test_repo_configs_valid():
    root = os.path.join(os.path.dirname(__file__), "..", "runs")
    for f in ("stage1.json", "stage1_dose05.json", "v4.json", "ultrasound.json", "sb3.json"):
        assert load(os.path.join(root, f)).git_hash


def test_checkpoint_resume(tmp_path):
    p = str(tmp_path / "x.ckpt")
    calls = []
    ck = Checkpoint(p, every=0)
    ck.blob("trunk", lambda: calls.append("fit") or 42)
    ck.finish("1001/1.1", {"ok": 1})
    ck2 = Checkpoint(p)  # «новая сессия»
    assert ck2.done("1001/1.1") and not ck2.done("1001/1.2")
    assert ck2.blob("trunk", lambda: calls.append("fit again") or 0) == 42
    assert calls == ["fit"]


def test_journal(tmp_path):
    p = str(tmp_path / "j.csv")
    cfg = load(BASE)
    journal.append(p, cfg, 1001, "1.1 habituation", {"drop_pp": 99.0}, True)
    journal.append(p, cfg, 1002, "1.1 habituation", {"drop_pp": 98.0}, True)
    rows = journal.read(p)
    assert len(rows) == 2 and rows[0]["git_hash"] == "abc" and rows[1]["seed"] == "1002"
    assert json.loads(rows[0]["metrics"])["drop_pp"] == 99.0


def test_every_experiment_has_driver():
    assert set(run.EXPERIMENTS) == set(EXPERIMENTS)
    with pytest.raises(ConfigError):
        load(dict(BASE, experiment="nope"))


def test_confirm_stays_sealed():
    with pytest.raises(ConfigError):
        load(dict(BASE, experiment="confirm"))  # явные сиды в confirm запрещены
    cfg = load(dict(BASE, experiment="confirm", seed="sealed", params={"hypothesis": "H3"}))
    with pytest.raises(confirm.SealedError):
        confirm.run(cfg, None, None)  # без --unseal
    with pytest.raises(confirm.SealedError):
        confirm.run(replace(cfg, git_hash="abc+dirty"), None, None, allowed=True)
    with pytest.raises(confirm.SealedError):
        confirm.run(replace(cfg, params={"hypothesis": "H2"}), None, None, allowed=True)


@pytest.mark.slow
@pytest.mark.parametrize(("config", "result"), [("stage1", "trunk_stage1"), ("ultrasound", "ultrasound")])
def test_results_rebuilt_by_runs(tmp_path, config, result):
    """results/*.json — ровно то, что сейчас считает код через runs.run (ZEP-38)."""
    root = Path(__file__).resolve().parent.parent
    raw = json.loads((root / "runs" / f"{config}.json").read_text())
    raw["params"]["results"] = str(tmp_path / result)
    if config == "stage1":
        raw["params"]["results"] += ".json"
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(raw))
    assert run.main([str(cfg_path), "--out", str(tmp_path / "out")]) == 0
    got = json.loads((tmp_path / f"{result}.json").read_text())
    want = json.loads((root / "results" / f"{result}.json").read_text())
    assert _flat(got) == pytest.approx(_flat(want), rel=1e-7, abs=1e-9)  # другая машина: шум в 15-м знаке


def _flat(x, key=""):
    """Вложенный json → {путь: число или строка} для сравнения с допуском."""
    if isinstance(x, dict):
        return {k: v for n, y in x.items() for k, v in _flat(y, f"{key}/{n}").items()}
    if isinstance(x, list):
        return {k: v for i, y in enumerate(x) for k, v in _flat(y, f"{key}/{i}").items()}
    return {key: float(x) if isinstance(x, (bool, int, float)) else x}


def test_repo_configs_use_heldout_seeds():
    """Прогоны стадии 1 и бейзлайны — на тех же отложенных сидах, что и вехи."""
    root = Path(__file__).resolve().parent.parent / "runs"
    for f in ("stage1.json", "stage1_dose05.json", "ultrasound.json", "sb3.json"):
        assert tuple(load(root / f).seed) == HELDOUT_SEEDS, f
