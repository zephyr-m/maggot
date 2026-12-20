"""Прятки в 3D-комнате (ZEP-121): тряпка скрывает игрушку, исходы «возможно», «невозможно», контроль."""

import numpy as np
import pytest

from worlds.room3d import hide

FAST = {"real": False, "body": False, "glade": False}  # шар вместо скана: та же сцена, быстрее


@pytest.fixture(scope="module")
def trials():
    return {k: hide.trial(k, 1001, **FAST) for k in hide.KINDS}


def _at(trials, kind, phase, k=-1):
    frames, phases = trials[kind]
    return frames[[i for i, p in enumerate(phases) if p == phase][k]].astype(float)


def test_cloth_hides_the_toy_so_secret_removal_is_unseen(trials):
    """Given игрушку накрыли, When её тайно убрали под тряпкой, Then кадры ожидания те же, что у «возможно»:
    глаза ничего не видят; и у контроля, где игрушки не было, ожидание выглядит так же."""
    for kind in ("impossible", "control"):
        assert np.abs(_at(trials, kind, "wait") - _at(trials, "possible", "wait")).max() <= 1
        assert np.abs(_at(trials, kind, "wait", 0) - _at(trials, "possible", "wait", 0)).max() <= 1


def test_lift_shows_possible_or_impossible_outcome(trials):
    """Given тряпку подняли, Then «возможно» — игрушка на месте, «невозможно» — пусто, как в контроле;
    а до пряток игрушку видно у «возможно» и «невозможно», у контроля — нет."""
    seen = np.abs(_at(trials, "possible", "look") - _at(trials, "impossible", "look")).mean()
    empty = np.abs(_at(trials, "impossible", "look") - _at(trials, "control", "look")).max()
    assert seen > 0.05 and empty <= 1
    assert np.abs(_at(trials, "possible", "show") - _at(trials, "impossible", "show")).max() <= 1
    assert np.abs(_at(trials, "possible", "show") - _at(trials, "control", "show")).mean() > 0.05
    frames, phases = trials["possible"]
    assert frames.shape == (len(phases), 2, 64, 64, 3) and frames.dtype == np.uint8


def test_unknown_trial_is_refused():
    with pytest.raises(ValueError):
        hide.trial("magic", 1001, **FAST)
