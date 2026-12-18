import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from worlds.prenatal.waves import wave_clip
from worlds.prenatal.womb_env import WombEnv


@pytest.mark.parametrize("obs_mode,task", [("state", "none"), ("state", "reach"), ("pixels", "none")])
def test_gymnasium_api(obs_mode, task):
    check_env(WombEnv(obs_mode=obs_mode, task=task), skip_render_check=True)


def test_seed_reproducible():
    a, b = WombEnv(obs_mode="pixels"), WombEnv(obs_mode="pixels")
    oa, _ = a.reset(seed=5)
    ob, _ = b.reset(seed=5)
    for act in [0, 1, 2, 3, 2, 2]:
        oa, *_ = a.step(act)
        ob, *_ = b.step(act)
    np.testing.assert_array_equal(oa, ob)


def test_pixels_are_16x16_and_show_agent():
    env = WombEnv(n_objects=0, obs_mode="pixels", noise=0.0)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (16, 16) and obs.dtype == np.float32
    r, c = np.unravel_index(obs.argmax(), obs.shape)
    assert r >= 13 and 6 <= c <= 9  # агент внизу посередине


def test_reach_rewards_success():
    env = WombEnv(n_objects=0, task="reach")
    env.reset(seed=0)
    env.target_x = 0.7
    for _ in range(200):
        _, r, term, _trunc, _ = env.step(2)
        if term:
            break
    assert term and r == 1.0


def test_spontaneous_waves():
    """Волны идут одна за другой, между ними есть тихие кадры (рефрактерный период)."""
    c = wave_clip(np.random.default_rng(0), n_frames=80)
    assert c.shape == (80, 16, 16) and c.dtype == np.float32
    loud = c.reshape(80, -1).max(1) > 0.3
    assert 0.3 < loud.mean() < 0.95
    starts = np.flatnonzero(loud[1:] & ~loud[:-1])
    assert len(starts) >= 2
