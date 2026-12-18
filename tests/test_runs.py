"""Конфиг прогона, журнал и чекпоинты (ZEP-2..4)."""

import json
import os
from dataclasses import replace

import pytest

from runs import confirm, journal, run
from runs.checkpoint import Checkpoint
from runs.config import EXPERIMENTS, ConfigError, load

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
    for f in ("stage1.json", "stage1_dose05.json", "v4.json", "ultrasound.json"):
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
