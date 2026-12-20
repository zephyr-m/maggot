"""Прогон на Kaggle (ZEP-108): ноутбук получает ветку и конфиг, видеокарта включена."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import kaggle_run  # noqa: E402


def test_kernel_bakes_ref_config_and_gpu(tmp_path):
    kid = kaggle_run.kernel("runs/hands.json", "claude/x", tmp_path)
    assert kid == "zephyrmuldash/maggot-hands"
    code = (tmp_path / "run_kaggle.py").read_text(encoding="utf-8")
    assert "REF = 'claude/x'" in code
    assert "CONFIG = 'runs/hands.json'" in code
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["enable_gpu"] is True
    assert meta["id"] == kid
    assert meta["code_file"] == "run_kaggle.py"


def test_report_puts_verdict_renderer_and_results_into_annotations(tmp_path, monkeypatch, capsys):
    (tmp_path / "deep").mkdir()
    (tmp_path / "deep" / "returncode.txt").write_text("1\n")
    (tmp_path / "renderer.txt").write_text("Tesla T4/PCIe/SSE2\n")
    (tmp_path / "hands.json").write_text('{"2.5h": {"passed": false}}')
    log = type("R", (), {"stdout": "seed 1001 2.5h: done\nFAIL"})()
    monkeypatch.setattr(kaggle_run.subprocess, "run", lambda *a, **k: log)
    args = type("A", (), {"config": "runs/hands.json", "ref": "main"})()
    with pytest.raises(SystemExit):  # FAIL вехи — красная проверка
        kaggle_run._report("zephyrmuldash/maggot-hands", tmp_path, args)
    out = capsys.readouterr().out
    assert "глаза рисует Tesla T4" in out
    assert '::notice::hands.json: {"2.5h": {"passed": false}}' in out
    assert "::error::вехи не пройдены (код 1)" in out
    assert "seed 1001 2.5h: done%0AFAIL" in out


def test_deps_kernel_keyed_by_lock_and_run_mounts_it(tmp_path):
    did = kaggle_run.deps_kernel("claude/x", tmp_path / "deps")
    key = kaggle_run.deps_key()
    assert did == f"zephyrmuldash/maggot-deps-{key}"
    code = (tmp_path / "deps" / "deps_kaggle.py").read_text(encoding="utf-8")
    assert f"KEY = '{key}'" in code and "REF = 'claude/x'" in code
    meta = json.loads((tmp_path / "deps" / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["code_file"] == "deps_kaggle.py" and meta["enable_gpu"] is False
    kaggle_run.kernel("runs/hands.json", "claude/x", tmp_path / "run", did)
    run = json.loads((tmp_path / "run" / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert run["kernel_sources"] == [did]
    assert f"DEPS = '{key}'" in (tmp_path / "run" / "run_kaggle.py").read_text(encoding="utf-8")


def test_deps_reused_when_already_built(tmp_path, monkeypatch):
    done = type("R", (), {"stdout": 'status "KernelWorkerStatus.COMPLETE"', "returncode": 0})()
    monkeypatch.setattr(kaggle_run.subprocess, "run", lambda *a, **k: done)
    pushed = []
    monkeypatch.setattr(kaggle_run, "_kaggle", lambda *a: pushed.append(a))
    assert kaggle_run._deps("main", tmp_path, 0).endswith(kaggle_run.deps_key())
    assert pushed == []
