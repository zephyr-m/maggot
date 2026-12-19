"""Связка граней (ZEP-22): голова учится ждать звук по смене картинки и формы, без учителя."""

import numpy as np

from heads.binding import FACETS, Binding, Loudness, What, agreement, motion, onset, sharpness
from milestones.stage2 import m2_1_binding as m21
from milestones.stage2 import m2_4_what as m24
from milestones.stage2 import m2_6_heavy as m26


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


def _decoupled_toy(rng, n=60):
    """Удар — разворот вниз→вверх со звуком; тихая смена той же резкости — разворот вверх→вниз."""
    y, sound = np.zeros(n), np.zeros((n, 8))
    hit, quiet = int(rng.integers(10, 25)), int(rng.integers(35, 50))
    v = rng.uniform(0.02, 0.05)
    y[:hit] = v * (hit - np.arange(hit))  # падает к полу
    y[hit:quiet] = v * (np.arange(quiet - hit))  # отскок вверх
    y[quiet:] = y[quiet - 1] - v * np.arange(n - quiet)  # тихо пошёл вниз
    sound[hit + 1 :, :] = np.exp(-np.arange(n - hit - 1) / 3.0)[:, None]  # разворот виден в hit + 1
    x = np.c_[y, rng.normal(0, 1e-4, (n, 2))]
    return {"picture": motion(x), "shape": motion(x)}, sound


def test_motion_sees_sign_of_change():
    x = np.r_[np.arange(5.0), 4 - np.arange(5.0)][:, None]
    m = motion(x)
    assert m.shape == (10, 3) and not m[:2, :2].any()
    assert np.allclose(m[:, 0], np.abs(m[:, 1]))  # модуль и знак одной смены


def test_decoupled_probe_random_at_chance_trained_above():
    """2.1′: тихая смена той же резкости не обманывает обученную, а случайные — на уровне случая."""
    rng = np.random.default_rng(0)
    day, test = [_decoupled_toy(rng) for _ in range(40)], [_decoupled_toy(rng) for _ in range(40)]
    dims = dict.fromkeys(FACETS, 3 * 3)
    head = Binding(dims)
    for feats, sound in day:
        head.learn(feats, sound)
    test = [(feats, onset(sound)) for feats, sound in test]
    assert m21.decoupled(head, test, "picture") > 0.9
    rand = np.mean([m21.decoupled(Binding(dims, seed=k), test, "picture") for k in range(20)])
    assert abs(rand - 0.5) < 0.2


def test_what_binds_sound_to_its_own_picture():
    """2.4 (ZEP-87): звук удара ждёт картинку своего предмета, а не другого; перемешанные пары — нет."""
    rng = np.random.default_rng(0)
    kinds = rng.integers(4, size=200)
    proto_s, proto_p = rng.normal(size=(4, 8)), rng.normal(size=(4, 10))
    sound = proto_s[kinds] + rng.normal(0, 0.3, (200, 8))
    pic = proto_p[kinds] + rng.normal(0, 0.3, (200, 10))
    w = What().learn(sound[:150], pic[:150])
    m = w.match(sound[150:], pic[150:])
    assert m24.own_vs_other(m, kinds[150:], rng) > 0.9
    shuffled = What().learn(sound[:150], pic[:150][rng.permutation(150)])
    assert abs(m24.own_vs_other(shuffled.match(sound[150:], pic[150:]), kinds[150:], rng) - 0.5) < 0.2


def test_loudness_expects_heavy_louder():
    """2.6 (ZEP-57): по виду ждёт громкость; подменённый звук другой тяжести удивляет сильнее."""
    rng = np.random.default_rng(0)
    weight = rng.uniform(0, 1, 300)
    pic = np.c_[weight, rng.normal(size=(300, 3))] + rng.normal(0, 0.05, (300, 4))
    loud = 2 * weight + rng.normal(0, 0.1, 300)
    exp = Loudness().learn(pic[:200], loud[:200]).expect(pic[200:])
    fake = m26.swapped(loud[200:], weight[200:] > 0.5, rng)
    assert m26.pair_acc(exp, loud[200:], fake) > 80
    assert abs(m26.pair_acc(np.full(100, loud.mean()), loud[200:], fake) - 50) < 20  # без вида — случай
