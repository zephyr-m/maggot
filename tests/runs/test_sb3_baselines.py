import json

import pytest

from runs import run


@pytest.mark.slow
def test_ppo_beats_random_in_womb(tmp_path):
    pytest.importorskip("stable_baselines3")
    cfg = {"name": "sb3", "experiment": "sb3", "seed": [1001, 1002, 1003], "sleep_dose": 0.0, "stage": 0}
    cfg["params"] = {"timesteps": 15000, "algos": ["PPO"], "margin_pp": 20.0}
    path = tmp_path / "sb3.json"
    path.write_text(json.dumps(cfg))
    assert run.main([str(path), "--out", str(tmp_path)]) == 0
