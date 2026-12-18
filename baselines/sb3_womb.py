"""Простые бейзлайны Stable-Baselines3 в утробе (задача reach) по 3 сидам,
сводка через rliable: IQM и 95% stratified bootstrap CI.

    python baselines/sb3_womb.py [timesteps]   # по умолчанию 20000, ~2–3 мин на CPU

Это санити-чек среды и стенда, а не веха: доказывает, что Womb-v0 обучаема
стандартным RL и что сводка по сидам работает.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from milestones.seeds import rliable_iqm  # noqa: E402
from milestones.thresholds import HELDOUT_SEEDS  # noqa: E402
from worlds.womb_env import WombEnv  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def make_env(seed=None):
    return WombEnv(n_objects=0, max_steps=150, obs_mode="state", task="reach")


def evaluate(policy, seed, episodes=20):
    env = make_env()
    succ = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed * 1000 + ep)
        done = False
        while not done:
            obs, r, term, trunc, _ = env.step(policy(obs))
            done = term or trunc
        succ.append(float(term))
    return 100 * float(np.mean(succ))  # % эпизодов, где цель достигнута


def run(timesteps=20000, seeds=HELDOUT_SEEDS, algos=("PPO", "A2C")):
    import stable_baselines3 as sb3
    scores = {"random": []}
    for s in seeds:
        rng = np.random.default_rng(s)
        scores["random"].append(evaluate(lambda o: int(rng.integers(4)), s))
    for name in algos:
        scores[name] = []
        for s in seeds:
            model = getattr(sb3, name)("MlpPolicy", make_env(), seed=s, verbose=0, device="cpu")
            model.learn(total_timesteps=timesteps)
            scores[name].append(evaluate(lambda o: int(model.predict(o, deterministic=True)[0]), s))
    summary = {k: {"per_seed": v, "mean": float(np.mean(v)), **rliable_iqm(v)} for k, v in scores.items()}
    return summary


if __name__ == "__main__":
    ts = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    res = run(ts)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "sb3_womb.json"), "w") as f:
        json.dump({"timesteps": ts, "metric": "success_pp", "results": res}, f, indent=2)
    for k, v in res.items():
        print(f"{k:7s} success={v['mean']:.1f}%  IQM={v.get('iqm', float('nan')):.1f}  CI95={v.get('ci95')}")
