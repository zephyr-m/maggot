"""Утроба как Gymnasium-среда (https://gymnasium.farama.org).

Обёртка над PhysicsWorld (Pymunk). Два вида наблюдения:
  obs_mode="state"  — вектор состояния PhysicsWorld.obs();
  obs_mode="pixels" — размытый кадр 16×16 с шумом («через живот»), float32 в [0, 1.5].
Две задачи:
  task="none"  — награды нет (стадия 1: учимся только предсказывать);
  task="reach" — дойти до цели по x; цель добавляется в конец вектора состояния.
             Нужна только для простых бейзлайнов Stable-Baselines3.
"""

from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from worlds import render16
from worlds.prenatal.physics2d import H, PhysicsWorld, W


class WombEnv(gym.Env):
    metadata: ClassVar[dict] = {"render_modes": ["rgb_array"], "render_fps": 60}

    def __init__(
        self, n_objects=3, max_steps=500, obs_mode="state", task="none", noise=0.02, render_mode=None
    ):
        assert obs_mode in ("state", "pixels") and task in ("none", "reach")
        assert not (task == "reach" and obs_mode == "pixels"), "reach: цель видна только в state"
        self.world = PhysicsWorld(n_objects=n_objects, max_steps=max_steps)
        self.obs_mode, self.task, self.noise = obs_mode, task, noise
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(4)
        if obs_mode == "pixels":
            self.observation_space = spaces.Box(0.0, 1.5, (render16.SIZE, render16.SIZE), np.float32)
        else:
            n = 5 + 4 * n_objects + (1 if task == "reach" else 0)
            self.observation_space = spaces.Box(-np.inf, np.inf, (n,), np.float32)
        self.target_x = 0.5

    def _pixels(self):
        f = render16.blank()
        a = self.world.agent
        render16.splat(f, a.position.x / W, a.position.y / H, radius=15 / W, intensity=1.0)
        for b in self.world.objects:
            render16.splat(f, b.position.x / W, b.position.y / H, radius=12 / W, intensity=0.6)
        return render16.finish(f, self.noise, self.np_random)

    def _obs(self):
        if self.obs_mode == "pixels":
            return self._pixels()
        o = self.world.obs()
        if self.task == "reach":
            o = np.append(o, np.float32(self.target_x))
        return o.astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.world.rng = np.random.default_rng(self.np_random.integers(2**31))
        self.world.reset()
        if self.task == "reach":
            self.target_x = float(self.np_random.uniform(0.1, 0.9))
        return self._obs(), {}

    def step(self, action):
        _, _, done, info = self.world.step(int(action))
        reward = 0.0
        terminated = False
        if self.task == "reach":
            dist = abs(self.world.agent.position.x / W - self.target_x)
            reward = -dist
            if dist < 0.03:
                reward, terminated = 1.0, True
        return self._obs(), float(reward), terminated, bool(done), info

    def render(self):
        return self.world.render_rgb() if self.render_mode == "rgb_array" else None


gym.register(id="Womb-v0", entry_point="worlds.prenatal.womb_env:WombEnv")
