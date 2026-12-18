"""Пренатальные каналы в родительской метакогниции (ZEP-21, спека §12): ритм, эфферентная копия, пропуск канала."""

import numpy as np
import pytest

from parent import Parent
from worlds.prenatal import womb
from worlds.prenatal.heartbeat import BPM, FPS, heartbeat

KW = {"n_env": 80, "n_events": 40, "n_drift": 20, "n_waves": 20}


def test_heartbeat_rhythm():
    h = heartbeat(np.random.default_rng(0), 400)
    x = h - h.mean()
    ac = np.correlate(x, x, "full")[len(x) - 1 :]
    lo, hi = int(FPS * 60 / BPM[1]) - 1, int(FPS * 60 / BPM[0]) + 2
    lag = lo + int(ac[lo:hi].argmax())
    assert ac[lag] > 0.5 * ac[0]  # ритм есть
    assert 60 * FPS / BPM[1] - 1 <= lag <= 60 * FPS / BPM[0] + 1


def test_channels_change_body_not_frames():
    full = womb.womb_clips(3, n_env=6, n_events=4, n_drift=2, n_waves=2, body_dropout=0.0)
    one = womb.womb_clips(3, n_env=6, n_events=4, n_drift=2, n_waves=2, channels=("waves",))
    assert len(full) == len(one)
    for a, b in zip(full, one, strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))  # кадры те же (H3)
        assert a.body.shape == (len(a), womb.BODY_DIM)
        assert not womb.body_of(b).any()
    assert all(c.body[:, : womb.N_CMD].sum(1).min() == 1 for c in full[:6])  # копия команды
    assert not any(c.body[:, : womb.N_CMD].any() for c in full[6:])  # у зрительных нет
    assert all(c.body[:, -1].max() > 0.5 for c in full)  # сердце всегда


def test_body_dropout():
    clips = womb.womb_clips(4, n_env=20, n_events=40, n_drift=20, n_waves=20)
    on = np.mean([womb.body_of(c).any() for c in clips])
    assert 0.35 < on < 0.65


@pytest.fixture(scope="module")
def fitted():
    tr = Parent(7).fit(womb.womb_clips(7, body_dropout=0.0, **KW), space_epochs=10, time_epochs=40)
    tr.learning = False
    test = womb.womb_clips(
        8, n_env=30, n_events=0, n_drift=0, n_waves=0, body_dropout=0.0, push_rate=0.0
    )  # своё
    return tr, test


def _sense_errors(tr, clips, shuffle=False):
    rng, E, base = np.random.default_rng(0), [], []
    for c in clips:
        b = womb.body_of(c).copy()
        if shuffle:
            b[:, : womb.N_CMD] = b[rng.permutation(len(b)), : womb.N_CMD]
        tr.reset()
        for f, bb in zip(c, b, strict=True):
            if tr.rs:
                _, _, s_hat = tr._predict(bb[: womb.N_CMD])
                E.append((s_hat - bb[womb.N_CMD :]) ** 2)
                base.append((b[:, womb.N_CMD :].mean(0) - bb[womb.N_CMD :]) ** 2)
            tr.step(f, bb)
    tr.reset()
    return np.mean(E, 0), np.mean(base, 0)


def test_parent_uses_efference_copy(fitted):
    """Своя копия команды предсказывает смещение тела лучше чужой (перемешанной)."""
    tr, test = fitted
    own, _ = _sense_errors(tr, test)
    shuffled, _ = _sense_errors(tr, test, shuffle=True)
    assert own[0] < 0.85 * shuffled[0] and own[1] < 0.85 * shuffled[1]  # dx, dy


def test_parent_learns_heart_rhythm(fitted):
    """Следующий удар сердца родительская метакогниция ждёт лучше, чем «средний уровень»."""
    tr, test = fitted
    err, base = _sense_errors(tr, test)
    assert err[-1] < 0.7 * base[-1]


def test_frames_only_protocol_still_works(fitted):
    tr, test = fitted
    tr.reset()
    errs = [tr.step(f) for f in np.asarray(test[0])]
    assert len(errs) == len(test[0]) and np.isfinite(errs).all()
