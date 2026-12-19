"""Мобиль над кроваткой (ZEP-84): толчок своей ножки качает мобиль; спаренный — не от ножки."""

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from prereg.sealed import SEALED
from worlds.postnatal import mobile


def test_is_gymnasium_env():
    check_env(gym.make("Mobile-v0").unwrapped, skip_render_check=True)


def test_kick_swings_mobile_for_seconds():
    env = mobile.MobileEnv(concept="мяч")
    env.reset(seed=1)
    _, _, _, _, info = env.step(1)  # одна вспышка лепета: толчок
    assert info["pushed"]
    swing = [env.step(0)[4]["swing"] for _ in range(3 * mobile.FPS)]
    assert np.abs(swing[-mobile.FPS :]).max() > 0.02  # и через 2–3 с ещё качается
    env.reset(seed=1)
    still = [env.step(0)[4]["swing"] for _ in range(mobile.FPS)]
    assert np.abs(still).max() < 1e-9  # без толчка висит


def test_yoked_same_pushes_not_from_own_leg():
    tied = mobile.day(1001, 1200)
    yoked = mobile.day(1002, 1200, yoked=tied["pushed"])
    assert np.corrcoef(tied["kicked"], tied["pushed"])[0, 1] == pytest.approx(1.0)
    assert yoked["pushed"].sum() == tied["pushed"].sum()  # качается так же часто
    assert abs(np.corrcoef(yoked["kicked"], yoked["pushed"])[0, 1]) < 0.1  # но не от своей ножки


def test_sealed_refused_and_deterministic():
    with pytest.raises(ValueError):
        mobile.day(min(SEALED), 10)
    a, b = mobile.day(1001, 60), mobile.day(1001, 60)
    assert np.array_equal(a["frames"], b["frames"])
