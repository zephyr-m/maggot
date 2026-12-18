"""Простые бейзлайны Stable-Baselines3 в утробе (задача reach): обучить и оценить на сиде.

Это санити-чек среды и стенда, а не веха: доказывает, что Womb-v0 обучаема
стандартным RL. Прогон по сидам и сводка IQM — эксперимент sb3 в runs/
(python -m runs.run runs/sb3.json).
"""

import numpy as np

from worlds.prenatal.womb_env import WombEnv

ALGOS = ("PPO", "A2C")


def make_env():
    return WombEnv(n_objects=0, max_steps=150, obs_mode="state", task="reach")


def evaluate(policy, seed, episodes=20):
    """% эпизодов, где цель достигнута."""
    env = make_env()
    succ = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed * 1000 + ep)
        done = False
        while not done:
            obs, _r, term, trunc, _ = env.step(policy(obs))
            done = term or trunc
        succ.append(float(term))
    return 100 * float(np.mean(succ))


def score(algo, seed, timesteps):
    """Успех агента algo ("random" или алгоритм SB3) на сиде seed, в п. п."""
    if algo == "random":
        rng = np.random.default_rng(seed)
        return evaluate(lambda _o: int(rng.integers(4)), seed)
    import stable_baselines3 as sb3  # noqa: PLC0415 — тяжёлая зависимость, только в heavy

    model = getattr(sb3, algo)("MlpPolicy", make_env(), seed=seed, verbose=0, device="cpu")
    model.learn(total_timesteps=timesteps)
    return evaluate(lambda o: int(model.predict(o, deterministic=True)[0]), seed)
