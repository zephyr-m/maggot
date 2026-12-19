"""Дни после рождения (ZEP-76): клипы сцен с телом; сердце мамы только на руках, на руках тихо."""

import numpy as np
import pytest

from prereg.sealed import CONFIRM_SEEDS
from worlds.postnatal import life
from worlds.prenatal.womb import BODY_DIM, N_CMD, body_of


def test_clips_look_like_womb_clips_with_body():
    cs = life.clips(10010, 1.0, held=False)
    assert cs and all(c.shape == (life.LENGTH, 16, 16) for c in cs)
    b = body_of(cs[0])
    assert b.shape == (life.LENGTH, BODY_DIM)
    assert not b[:, :N_CMD].any()  # новорождённый лежит: команды нет
    assert (b[:, N_CMD + 2] == life.SUPPORT).all()


def test_heart_only_on_arms():
    held = np.concatenate([body_of(c)[:, -1] for c in life.clips(10010, 1.0, held=True)])
    crib = np.concatenate([body_of(c)[:, -1] for c in life.clips(10010, 1.0, held=False)])
    assert held.max() > 0.5 and not crib.any()


def test_arms_are_calm_one_thing_quiet_event():
    eps = life.episodes(10010, 3.0, calm=True)
    assert all(len(e.concepts) == 1 and e.event in life.CALM for e in eps)
    assert any(len(e.concepts) == 2 for e in life.episodes(10010, 3.0))  # мир шире: бывают пары


def test_sealed_seeds_refused():
    with pytest.raises(ValueError):
        life.clips(min(CONFIRM_SEEDS), 0.5, held=True)
