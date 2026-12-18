"""Эксперимент womb_demo: случайный агент 300 шагов в утробе на Pymunk, четыре кадра.

Санити-чек мира: наблюдение конечное, кадры рисуются. params.results — куда
положить картинку (results/physics2d_demo.png).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from runs import journal
from runs.config import ROOT, seeds_of
from worlds.prenatal.physics2d import PhysicsWorld

SHOW = (30, 120, 299)


def run(cfg, _ck, log_path):
    seed = seeds_of(cfg)[0]
    env = PhysicsWorld(n_objects=4, seed=seed)
    obs = env.reset()
    rng = np.random.default_rng(seed)
    frames = [env.render_rgb()]
    for t in range(300):
        obs, _r, _done, _info = env.step(rng.integers(4))
        if t in SHOW:
            frames.append(env.render_rgb())
    ok = bool(np.isfinite(obs).all())
    journal.append(log_path, cfg, seed, "womb demo", {"obs_dim": int(obs.size)}, ok)
    if "results" in cfg.params:
        fig, axs = plt.subplots(1, len(frames), figsize=(16, 3))
        for ax, f, t in zip(axs, frames, (0, *SHOW), strict=True):
            ax.imshow(f)
            ax.set_title(f"t={t + 1 if t else 0}")
            ax.axis("off")
        fig.tight_layout()
        path = Path(ROOT) / cfg.params["results"]
        fig.savefig(path, dpi=80)
        plt.close(fig)
        print("→", path)
    return {"womb demo": ok}
