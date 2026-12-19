"""Связка граней (ZEP-22): голова учится ждать звук по смене картинки и формы, без учителя."""

import numpy as np

from heads.binding import FACETS, Binding, agreement, onset, sharpness


def _toy(rng, n=60, hit=30):
    """Сцена-игрушка: предмет падает и в кадре hit резко останавливается — в этот же кадр звук."""
    y = np.r_[np.linspace(1, 0, hit), np.zeros(n - hit)]  # падает с постоянной скоростью и встаёт
    pic = np.c_[y, rng.normal(0, 1e-3, (n, 3))]
    shape = np.c_[-y, rng.normal(0, 1e-3, (n, 2))]
    sound = np.zeros((n, 8))
    sound[hit:, :] = np.exp(-np.arange(n - hit) / 3.0)[:, None]
    return {"picture": sharpness(pic), "shape": sharpness(shape)}, sound


def test_sharpness_and_onset_shapes():
    x = np.arange(20.0)[:, None] ** 2
    assert sharpness(x).shape == (20, 1) and not sharpness(x)[:2].any()
    s = np.zeros((10, 8))
    s[4:] = 1.0
    assert onset(s).argmax() == 4 and (onset(s) >= 0).all()
    assert agreement(np.ones(5), np.arange(5.0)) == 0.0  # постоянный ряд: связи нет


def test_learns_sound_in_step_and_tells_shift():
    rng = np.random.default_rng(0)
    scenes = [_toy(rng, hit=int(rng.integers(15, 45))) for _ in range(30)]
    head = Binding({f: scenes[0][0][f].shape[1] for f in FACETS})
    for feats, sound in scenes:
        head.learn(feats, sound)
    feats, sound = _toy(rng, hit=25)
    out = head.sync(feats, sound, shift=10)
    for k in ("picture", "shape", "transfer"):
        assert out[k][0] > 0.5 > out[k][1]  # в такт — связаны, сдвинуто — нет
