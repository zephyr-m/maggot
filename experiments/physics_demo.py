"""Демо утробы на Pymunk: случайный агент 300 шагов, сохраняет кадры в results/."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from worlds.physics2d import PhysicsWorld

out = os.path.join(os.path.dirname(__file__), "..", "results", "physics2d_demo.png")
env = PhysicsWorld(n_objects=4, seed=0)
obs = env.reset()
rng = np.random.default_rng(0)
frames = [env.render_rgb()]
for t in range(300):
    obs, r, done, info = env.step(rng.integers(4))
    if t in (30, 120, 299):
        frames.append(env.render_rgb())
fig, axs = plt.subplots(1, 4, figsize=(16, 3))
for ax, f, title in zip(axs, frames, ["t=0", "t=30", "t=120", "t=300"], strict=False):
    ax.imshow(f)
    ax.set_title(title)
    ax.axis("off")
plt.tight_layout()
plt.savefig(out, dpi=80)
print("obs dim", obs.shape, "->", os.path.abspath(out))
