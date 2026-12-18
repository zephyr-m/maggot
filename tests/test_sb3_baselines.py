import pytest


@pytest.mark.slow
def test_ppo_beats_random_in_womb():
    pytest.importorskip("stable_baselines3")
    from baselines.sb3_womb import run

    res = run(timesteps=15000, algos=("PPO",))
    assert res["PPO"]["iqm"] > res["random"]["iqm"] + 20, res
