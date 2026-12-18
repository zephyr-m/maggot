import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from worlds.physics2d import H, PhysicsWorld


def test_unsupported_object_falls():
    env = PhysicsWorld(n_objects=3, seed=1)
    obs0 = env.reset()
    for _ in range(120):
        obs, *_ = env.step(0)
    for i in range(3):
        y0, y1 = obs0[5 + 4 * i + 1], obs[5 + 4 * i + 1]
        assert y1 < y0 and y1 * H < 40  # упал и лежит на полу


def test_walls_hold_and_moves():
    env = PhysicsWorld(n_objects=0, seed=0)
    x0 = env.reset()[0]
    for _ in range(300):
        obs, *_ = env.step(2)
    assert obs[0] > x0 and obs[0] < 1.0  # ушёл вправо, но не сквозь стену


def test_jump_only_from_ground():
    env = PhysicsWorld(n_objects=0, seed=0)
    env.reset()
    for _ in range(30):
        env.step(0)
    assert env.on_ground()
    obs, *_ = env.step(3)
    assert obs[3] > 0  # летит вверх
    vy = obs[3]
    obs, *_ = env.step(3)  # в воздухе прыжок не срабатывает
    assert obs[3] < vy
