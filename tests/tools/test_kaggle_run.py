"""Прогон на Kaggle (ZEP-108): ноутбук получает ветку и конфиг, видеокарта включена."""

import json
import sys
from pathlib import Path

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
