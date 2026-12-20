"""Прогон на Modal (ZEP-108): вывод ложится в папку, итог — в аннотациях проверки PR."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import modal_run  # noqa: E402


def test_function_runs_on_cpu_like_official_record_with_cache_volume():
    assert modal_run.GPU is None
    assert modal_run.CPU >= 8
    assert modal_run.CACHE == "/cache"


def test_report_writes_files_and_annotations(tmp_path, capsys):
    res = {
        "code": "1",
        "renderer": "Tesla T4/PCIe/SSE2",
        "files": {"results/hands.json": b'{"2.5h": {"passed": false}}', "journal.csv": b"a\n"},
        "tail": "seed 1001 2.5h: done\nFAIL",
    }
    assert modal_run.report(res, "runs/hands.json", "main", tmp_path) == 1  # FAIL вехи — красная проверка
    assert (tmp_path / "results" / "hands.json").read_bytes() == res["files"]["results/hands.json"]
    out = capsys.readouterr().out
    assert "глаза рисует Tesla T4" in out
    assert '::notice::results/hands.json: {"2.5h": {"passed": false}}' in out
    assert "::error::вехи не пройдены (код 1)" in out
    assert "done%0AFAIL" in out


def test_report_crash_is_named(tmp_path, capsys):
    res = {
        "code": "1",
        "renderer": "llvmpipe",
        "files": {},
        "tail": "Traceback (most recent call last):\nFileNotFoundError",
    }
    assert modal_run.report(res, "runs/permanence.json", "main", tmp_path) == 1
    assert "::error::сбой прогона (код 1)" in capsys.readouterr().out


def test_report_without_gpu_fails(tmp_path, capsys):
    res = {"code": "gpu", "renderer": "llvmpipe", "files": {}, "tail": ""}
    assert modal_run.report(res, "runs/hands.json", "main", tmp_path) == 1
    assert "::error::Modal без видеокарты" in capsys.readouterr().out
