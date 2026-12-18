"""Моторный лепет и эфферентная копия (ZEP-21, спека §12)."""

import numpy as np

from worlds.prenatal.babbling import EfferenceComparator, babble, babble_actions, efference_clips
from worlds.prenatal.womb import womb_env_clips


def test_babble_is_bursts_with_rests_and_no_goal():
    a = babble_actions(np.random.default_rng(0), 4000)
    assert set(np.unique(a)) == {0, 1, 2, 3}
    moves = a[a > 0]
    share = np.bincount(moves, minlength=4)[1:] / len(moves)
    assert np.all(np.abs(share - 1 / 3) < 0.05)  # без цели: примитивы равновероятны
    runs = np.diff(np.flatnonzero(np.diff(a) != 0))
    assert runs.mean() >= 2  # вспышки, а не дрожь каждый шаг
    assert 0.3 < (a == 0).mean() < 0.8  # есть паузы


def test_channel_shapes_and_seed():
    e1 = babble(np.random.default_rng(3), 40)
    e2 = babble(np.random.default_rng(3), 40)
    assert e1["command"].shape == (40, 4) and e1["sensed"].shape == (40, 3)
    assert e1["frames"].shape == (40, 16, 16) and e1["frames"].dtype == np.float32
    for k in e1:
        np.testing.assert_array_equal(e1[k], e2[k])
    assert len(efference_clips(np.random.default_rng(0), 3)) == 3


def _data(seed, n=6, steps=200):
    eps = [babble(np.random.default_rng(seed + i), steps, n_objects=0) for i in range(n)]
    return np.concatenate([e["command"] for e in eps]), np.concatenate([e["sensed"] for e in eps])


def test_command_predicts_sensation():
    """Копия команды объясняет ощущение на отложенных эпизодах, перемешанная — нет."""
    c, s = _data(0)
    ct, st = _data(100)
    cmp = EfferenceComparator().fit(c, s)
    own = cmp.mismatch(ct, st).mean()
    shuffled = cmp.mismatch(np.random.default_rng(1).permutation(ct), st).mean()
    assert own < 0.5 * shuffled
    dx = cmp.predict(np.eye(4, dtype=np.float32), np.zeros((4, 3), np.float32))[:, 0]
    assert dx[1] < 0 < dx[2]  # влево — влево, вправо — вправо


def test_external_push_is_surprise():
    """Чужое движение (толчок извне) даёт ошибку сверки выше своего."""
    c, s = _data(0)
    cmp = EfferenceComparator().fit(c, s)
    stay = np.eye(4, dtype=np.float32)[[0, 0]]
    pushed = np.array([[0, 0, 1], [0.02, 0, 1]], np.float32)  # стоял, а сдвинуло вправо
    still = np.array([[0, 0, 1], [0, 0, 1]], np.float32)
    assert cmp.mismatch(stay, pushed)[1] > 5 * cmp.mismatch(stay, still)[1]


class _Loop:
    """Петля тела-заглушка: всегда «вправо», наверх отдаёт номер шага."""

    def reset(self):
        self.t = 0

    def motor(self, command):
        return 2

    def sense(self, command, sensed):
        self.t += 1
        return np.array([self.t, command], np.float32)


def test_body_loop_port():
    """Петля тела (порт для спинного мозга, ZEP-44): команда в тело и её копия — после петли,
    лепет (actions) — как заказан, felt — что петля отдала; без петли felt нет."""
    e = babble(np.random.default_rng(3), 20, loop=_Loop())
    bare = babble(np.random.default_rng(3), 20)
    np.testing.assert_array_equal(e["actions"], bare["actions"])
    assert (e["command"].argmax(1) == 2).all() and bare["felt"] is None
    np.testing.assert_array_equal(e["felt"], [[t + 1, 2] for t in range(20)])
    assert e["sensed"][:, 0].sum() > 0  # тело слушало петлю: уехало вправо


def test_pushes_are_world_and_do_not_shift_other_clips():
    """Толчки извне решает свой генератор: клипы без толчка те же, что в мире без толчков."""
    calm = womb_env_clips(np.random.default_rng(1), 20, push_rate=0.0)
    world = womb_env_clips(np.random.default_rng(1), 20)
    same = [np.array_equal(a, b) for a, b in zip(calm, world, strict=True)]
    assert 10 <= sum(same) < 20
