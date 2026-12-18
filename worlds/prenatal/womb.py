"""Поток «утробы» для обучения ствола (стадия 1, мир 1.A; каналы ZEP-21, спека §12).

Кадры 16×16, размыты и с шумом, из трёх источников:
  * Womb-v0 (Gymnasium, obs_mode="pixels"): плод шевелится моторным лепетом
    (worlds/prenatal/babbling.py), видна приглушённая физика;
  * возможные события (невозможного в утробе нет);
  * спонтанная активность: волны сетчатки (worlds/prenatal/waves.py) и медленно плывущие пятна.

Каналы входа (CHANNELS):
  "waves"     — кадры выше (зрительный поток утробы); есть всегда;
  "efference" — эфферентная копия: копия команды лепета + проприоцепция (dx, dy, опора);
  "rhythm"    — сердцебиение матери (worlds/prenatal/heartbeat.py).
Телесные каналы идут рядом с кадрами: вектор BODY_DIM на кадр в атрибуте clip.body
(см. BodyClip). Кадры от набора каналов не зависят (свой генератор), поэтому условия
«1 канал» и «3 канала» видят одни и те же кадры при равном числе шагов (H3, пререгистрация).

Пропуск канала (modality dropout, Neverova et al. 2016, ModDrop): у доли body_dropout
клипов телесный вход обнулён. Ствол учится жить и без него: вехи подают только кадры.
"""

import gymnasium as gym  # noqa: F401
import numpy as np

import worlds.prenatal.womb_env  # noqa: F401  регистрирует Womb-v0
from worlds import scenes
from worlds.prenatal.babbling import N_ACTIONS, babble
from worlds.prenatal.heartbeat import heartbeat
from worlds.prenatal.waves import wave_clips

CHANNELS = ("waves", "efference", "rhythm")
SOURCES = ("env", "events", "drift", "waves")  # источники зрительного потока утробы: регион SEEKING
N_CMD = N_ACTIONS  # копия команды (one-hot)
N_SENSE = 4  # dx, dy, опора, сердце
BODY_DIM = N_CMD + N_SENSE
PROPRIO_SCALE = 30.0  # смещение за кадр ~0.017 мира → порядка 0.5


class BodyClip(np.ndarray):
    """Клип кадров (T, 16, 16) с телесным входом .body (T, BODY_DIM).

    Для старого кода это обычный массив кадров; ствол читает .body, если он есть.
    Строка body[t] = [копия команды, выданной перед кадром t; dx, dy, опора; сердце].
    .source — номер источника в SOURCES (регион, в котором SEEKING меряет прогресс)."""

    def __new__(cls, frames, body, source=0):
        obj = np.asarray(frames, np.float32).view(cls)
        obj.body = np.asarray(body, np.float32)
        obj.source = source
        return obj

    def __array_finalize__(self, obj):
        self.body = getattr(obj, "body", None)
        self.source = getattr(obj, "source", 0)


def body_of(clip):
    """Телесный вход клипа (T, BODY_DIM); нули, если канала нет."""
    b = getattr(clip, "body", None)
    if b is None or len(b) != len(clip):
        return np.zeros((len(clip), BODY_DIM), np.float32)
    return b


def source_of(clip):
    """Источник клипа (индекс в SOURCES); 0, если клип не из утробы."""
    return getattr(clip, "source", 0)


def womb_env_clips(rng, n, length=16, skip=3, n_objects=3):
    """Клипы из Womb-v0 под моторный лепет: кадр через skip шагов среды.
    BodyClip: в .body копия команды и проприоцепция (сердца нет)."""
    out = []
    for _ in range(n):
        e = babble(rng, length, n_objects=n_objects, skip=skip)
        prop = e["sensed"].copy()
        prop[:, :2] *= PROPRIO_SCALE
        out.append(_with_body(e["frames"], e["command"], prop, None, True))
    return out


def drift_clips(rng, n, length=16):
    return [scenes.habituation_clip(rng, n_frames=length) for _ in range(n)]


def _with_body(frames, cmd, prop, heart, keep, source=0):
    body = np.zeros((len(frames), BODY_DIM), np.float32)
    if keep:
        if cmd is not None:
            body[:, :N_CMD], body[:, N_CMD : N_CMD + 3] = cmd, prop
        if heart is not None:
            body[:, -1] = heart
    return BodyClip(frames, body, source)


def womb_clips(seed, n_env=150, n_events=300, n_drift=150, n_waves=150, channels=CHANNELS, body_dropout=0.5):
    """Весь опыт утробы для одного сида (сиды утробы не пересекаются с тестовыми стимулами).

    channels: какие каналы входа подавать (см. CHANNELS); "waves" обязателен.
    """
    assert "waves" in channels and set(channels) <= set(CHANNELS), channels
    rng = np.random.default_rng(10_000 + seed)
    env = womb_env_clips(rng, n_env)
    visual = scenes.voe_possible_clips(rng, n_events) + drift_clips(rng, n_drift) + wave_clips(rng, n_waves)
    ev, dr, wv = (SOURCES.index(k) for k in ("events", "drift", "waves"))
    sources = [ev] * n_events + [dr] * n_drift + [wv] * n_waves
    brng = np.random.default_rng([seed, 21])  # телесный поток: свой генератор
    eff, rhy = "efference" in channels, "rhythm" in channels
    out = []
    for c in env:
        keep = brng.random() >= body_dropout
        cmd, prop = c.body[:, :N_CMD], c.body[:, N_CMD : N_CMD + 3]
        out.append(
            _with_body(
                np.asarray(c), cmd if eff else None, prop, heartbeat(brng, len(c)) if rhy else None, keep
            )
        )
    for f, src in zip(visual, sources, strict=True):
        keep = brng.random() >= body_dropout
        out.append(_with_body(f, None, None, heartbeat(brng, len(f)) if rhy else None, keep, src))
    return out
