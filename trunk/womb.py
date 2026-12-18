"""Поток «утробы» для обучения ствола (стадия 1, мир 1.A).

Три источника, все кадры 16×16, размыты и с шумом:
  * Womb-v0 (Gymnasium, obs_mode="pixels") со случайными действиями — приглушённая физика;
  * возможные события (как обучающая часть IntPhys 2019: невозможного там нет);
  * спонтанная активность: волны сетчатки (worlds/waves.py) и медленно плывущие пятна.
"""
import gymnasium as gym
import numpy as np

import worlds.womb_env  # noqa: F401  регистрирует Womb-v0
from milestones import stimuli
from worlds.waves import wave_clips


def womb_env_clips(rng, n, length=16, skip=3, n_objects=3):
    """Клипы из Womb-v0: каждый кадр клипа — через skip шагов среды."""
    env = gym.make("Womb-v0", obs_mode="pixels", n_objects=n_objects, max_steps=10_000)
    clips = []
    obs, _ = env.reset(seed=int(rng.integers(2**31)))
    for i in range(n):
        if i % 8 == 0:
            obs, _ = env.reset(seed=int(rng.integers(2**31)))
        clip = []
        for _ in range(length):
            a = int(rng.integers(4))
            for _ in range(skip):
                obs, *_ = env.step(a)
            clip.append(obs)
        clips.append(np.stack(clip))
    env.close()
    return clips


def drift_clips(rng, n, length=16):
    return [stimuli.habituation_clip(rng, n_frames=length) for _ in range(n)]


def womb_clips(seed, n_env=150, n_events=300, n_drift=150, n_waves=150):
    """Весь опыт утробы для одного сида (сиды утробы не пересекаются с тестовыми стимулами)."""
    rng = np.random.default_rng(10_000 + seed)
    return (womb_env_clips(rng, n_env) + stimuli.voe_possible_clips(rng, n_events)
            + drift_clips(rng, n_drift) + wave_clips(rng, n_waves))
