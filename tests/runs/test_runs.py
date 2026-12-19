"""Конфиг прогона, журнал и чекпоинты (ZEP-2..4)."""

import json
from dataclasses import replace
from pathlib import Path

import mlflow
import numpy as np
import pytest

from milestones.seeds import MilestoneResult
from milestones.stage1 import m1_3_violation as m13
from milestones.thresholds import HELDOUT_SEEDS
from runs import config, journal, run, tracking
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
    monkeypatch.setattr(config, "git_hash", lambda: None)  # нет git и нет хеша в конфиге
    with pytest.raises(ConfigError):
        config.load(dict(BASE, git_hash="auto"))


def test_repo_configs_valid():
    root = Path(__file__).resolve().parents[2] / "runs"
    for f in (
        "stage1.json",
        "stage1_dose05.json",
        "v4.json",
        "ultrasound.json",
        "sb3.json",
        "womb_demo.json",
    ):
        assert load(root / f).git_hash


def test_checkpoint_resume(tmp_path):
    p = str(tmp_path / "x.ckpt")
    calls = []
    ck = Checkpoint(p, every=0)
    ck.blob("parent", lambda: calls.append("fit") or 42)
    ck.finish("1001/1.1", {"ok": 1})
    ck2 = Checkpoint(p)  # «новая сессия»
    assert ck2.done("1001/1.1") and not ck2.done("1001/1.2")
    assert ck2.blob("parent", lambda: calls.append("fit again") or 0) == 42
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
        confirm.run(replace(cfg, params={"hypothesis": "H4"}), None, None, allowed=True)


def test_confirm_resume_does_not_repeat_journal(tmp_path, monkeypatch):
    """Прогон оборвался и продолжен с чекпоинта: строки сидов в журнале не повторяются."""
    monkeypatch.setattr(confirm, "grow", lambda seeds, channels=None: None)
    monkeypatch.setattr(confirm, "brain", lambda seed, channels=None: seed)
    monkeypatch.setattr(
        confirm.m13,
        "check",
        lambda mk, seed, noise=0.02: MilestoneResult("1.3", True, {"pair_acc_pp": 100.0}),
    )
    cfg = replace(load(dict(BASE, git_hash="abc")), seed=[2001, 2002])
    ck, log = Checkpoint(str(tmp_path / "c.ckpt")), str(tmp_path / "j.csv")
    for _ in range(2):  # второй раз — как продолжение после обрыва
        confirm.h3(cfg, ck, log)
    seeds = [r["seed"] for r in journal.read(log) if r["milestone"].startswith("H3 1.3")]
    assert seeds == ["2001", "2002"]


def test_h3_prime_hard_and_own_seeds(monkeypatch):
    """H3′ (ZEP-82): свои запечатанные сиды 3001–3010 и трудная 1.3 (шум 0.2)."""
    got = {}
    monkeypatch.setitem(confirm.HYPOTHESES, "H3p", lambda cfg, ck, log: got.update(seeds=cfg.seed))
    cfg = load(dict(BASE, experiment="confirm", seed="sealed", params={"hypothesis": "H3p"}, git_hash="abc"))
    confirm.run(cfg, None, None, allowed=True)
    assert got["seeds"] == list(range(3001, 3011))
    assert confirm.H3_PRIME_NOISE == 0.2


def test_voe_noise_reaches_pairs():
    """Шум 1.3 доходит до кадров пар: тот же сид, другой шум — другие кадры."""
    a = m13.make_pairs(1001, per_kind=1)[0][0]
    b = m13.make_pairs(1001, per_kind=1, noise=0.2)[0][0]
    assert np.abs(a - b).mean() > 0.01


@pytest.mark.slow
@pytest.mark.parametrize(
    ("config", "result"),
    [
        ("stage1", "parent_stage1"),
        ("ultrasound", "ultrasound"),
        ("birth", "birth"),
        ("nights", "nights"),
        ("vision", "vision"),
        ("agency", "agency"),
    ],
)
def test_results_rebuilt_by_runs(tmp_path, config, result):
    """results/*.json — ровно то, что сейчас считает код через runs.run (ZEP-38)."""
    root = Path(__file__).resolve().parents[2]
    raw = json.loads((root / "runs" / f"{config}.json").read_text())
    raw["params"]["results"] = str(tmp_path / result)
    if config in ("stage1", "birth", "nights", "vision", "agency"):
        raw["params"]["results"] += ".json"
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(raw))
    assert run.main([str(cfg_path), "--out", str(tmp_path / "out")]) == 0
    got = json.loads((tmp_path / f"{result}.json").read_text())
    want = json.loads((root / "results" / f"{result}.json").read_text())
    # другой процессор CI: L-BFGS сходится чуть иначе, ECE 1.4 расходится на 3e-7 относительных
    assert _flat(got) == pytest.approx(_flat(want), rel=1e-6, abs=1e-9)


def _flat(x, key=""):
    """Вложенный json → {путь: число или строка} для сравнения с допуском."""
    if isinstance(x, dict):
        return {k: v for n, y in x.items() for k, v in _flat(y, f"{key}/{n}").items()}
    if isinstance(x, list):
        return {k: v for i, y in enumerate(x) for k, v in _flat(y, f"{key}/{i}").items()}
    return {key: float(x) if isinstance(x, (bool, int, float)) else x}


def test_repo_configs_use_heldout_seeds():
    """Прогоны стадии 1 и бейзлайны — на тех же отложенных сидах, что и вехи."""
    root = Path(__file__).resolve().parents[2] / "runs"
    for f in (
        "stage1.json",
        "stage1_dose05.json",
        "ultrasound.json",
        "sb3.json",
        "birth.json",
        "binding.json",
    ):
        assert tuple(load(root / f).seed) == HELDOUT_SEEDS, f


# ---------- MLflow (ZEP-43) ----------


def _mlflow_run(out):
    client = mlflow.MlflowClient(tracking_uri=tracking.uri(out))
    (r,) = client.search_runs([e.experiment_id for e in client.search_experiments()])
    return client, r


def test_tracking_logs_commit_seeds_metrics_artifacts(tmp_path):
    cfg = load(dict(BASE, seed=[1001, 1002], params={"results": "x.json", "n_per_class": 7}))
    res = tmp_path / "ultrasound.png"
    res.write_bytes(b"png")
    with tracking.track(cfg, tmp_path):
        for seed in (1001, 1002):
            journal.append(
                str(tmp_path / "j.csv"), cfg, seed, "1.1 habituation", {"drop_pp": seed - 1000.0}, True
            )
        journal.append(
            str(tmp_path / "j.csv"), cfg, 1001, "H3 1.3: 3 канала − 1", {"acc": {"a": 0.5}, "s": "x"}, None
        )
        tracking.artifact(res)
        tracking.verdicts({"1.1": True})
    client, r = _mlflow_run(tmp_path)
    assert r.info.status == "FINISHED" and r.info.run_name == "t"
    assert r.data.tags["mlflow.source.git.commit"] == "abc"
    assert r.data.params["seeds"] == "1001,1002" and r.data.params["params/n_per_class"] == "7.0"
    hist = client.get_metric_history(r.info.run_id, "1.1 habituation/drop_pp")
    assert sorted((m.step, m.value) for m in hist) == [(1001, 1.0), (1002, 2.0)]
    assert r.data.metrics["1.1 habituation/passed"] == 1.0 and r.data.metrics["verdict/1.1"] == 1.0
    assert "H3 1.3: 3 канала _ 1/acc/a" in r.data.metrics
    arts = {a.path for a in client.list_artifacts(r.info.run_id)}
    assert {"config.json", "journal.csv", "results"} <= arts
    assert [a.path for a in client.list_artifacts(r.info.run_id, "results")] == ["results/ultrasound.png"]
    assert (tmp_path / "j.csv").exists()  # CSV пишется как раньше


def test_tracking_failed_run_and_switch_off(tmp_path, monkeypatch):
    cfg = load(BASE)
    with pytest.raises(RuntimeError), tracking.track(cfg, tmp_path / "a"):
        raise RuntimeError("обрыв")
    assert _mlflow_run(tmp_path / "a")[1].info.status == "FAILED"
    monkeypatch.setenv(tracking.SWITCH, "0")
    with tracking.track(cfg, tmp_path / "b"):
        journal.append(str(tmp_path / "b" / "j.csv"), cfg, 1001, "1.1", {"x": 1.0}, True)
    assert not (tmp_path / "b" / "mlflow.db").exists() and (tmp_path / "b" / "j.csv").exists()


def test_run_main_tracks_whole_run(tmp_path, monkeypatch):
    """runs.run открывает run на весь прогон: строки журнала, вердикты, чекпоинт."""

    def fake(cfg, ck, log_path):
        journal.append(log_path, cfg, 1001, "1.1", {"x": 1.0}, True)
        ck.finish("1001/1.1", 1)
        return {"1.1": True}

    monkeypatch.setitem(run.EXPERIMENTS, "stage1", fake)
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(BASE))
    assert run.main([str(cfg_path), "--out", str(tmp_path / "out")]) == 0
    client, r = _mlflow_run(tmp_path / "out")
    assert r.data.metrics["1.1/x"] == 1.0 and r.data.tags["passed"] == "True"
    assert [a.path for a in client.list_artifacts(r.info.run_id, "checkpoint")] == ["checkpoint/t.ckpt"]
