"""Поток «утробы» для обучения родительской метакогниции (стадия 1, мир 1.A; каналы ZEP-21, спека §12).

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

Толчки извне (ZEP-44): доля PUSH_RATE клипов Womb-v0 получает один сильный толчок в бок
(PUSH; мать повернулась, рука на животе) — стимул рефлекса отдёргивания (spine/, §15).
Толчок в покое сдвигает тело втрое дальше своего шага; своё движение его гасит (команда
задаёт скорость), поэтому рефлекс ловит не каждый толчок.
Толчки — свойство мира, есть всегда; решает о них свой генератор (rng.spawn), поэтому
клипы без толчка те же, что и без толчков вообще. В петлю тела плода встаёт его спинной
мозг (loop, parent.gestation.womb_of): команда в тело и её копия — уже после рефлекса,
а то, что петля почувствовала (рефлекс, «больно»), идёт рядом с кадрами в clip.felt.

Пропуск канала (modality dropout, Neverova et al. 2016, ModDrop): у доли body_dropout
клипов телесный вход обнулён. Родительская метакогниция учится жить и без него: вехи подают только кадры.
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
SKIP = 3  # шагов среды на кадр Womb-v0 (и на шаг тела в утробе)
PUSH = 4_000.0  # импульс толчка извне: сдвиг ~⅓ мира за кадр, втрое больше своего (ZEP-44)
PUSH_RATE = 0.2  # доля клипов Womb-v0 с толчком


class BodyClip(np.ndarray):
    """Клип кадров (T, 16, 16) с телесным входом .body (T, BODY_DIM).

    Для старого кода это обычный массив кадров; родительская метакогниция читает .body, если он есть.
    Строка body[t] = [копия команды, выданной перед кадром t; dx, dy, опора; сердце].
    .source — номер источника в SOURCES (регион, в котором SEEKING меряет прогресс).
    .felt — что петля тела отдала наверх на каждом кадре (T, …) или None (петли не было)."""

    def __new__(cls, frames, body, source=0, felt=None):
        obj = np.asarray(frames, np.float32).view(cls)
        obj.body = np.asarray(body, np.float32)
        obj.source = source
        obj.felt = felt
        return obj

    def __array_finalize__(self, obj):
        self.body = getattr(obj, "body", None)
        self.source = getattr(obj, "source", 0)
        self.felt = getattr(obj, "felt", None)


def body_of(clip):
    """Телесный вход клипа (T, BODY_DIM); нули, если канала нет."""
    b = getattr(clip, "body", None)
    if b is None or len(b) != len(clip):
        return np.zeros((len(clip), BODY_DIM), np.float32)
    return b


def source_of(clip):
    """Источник клипа (индекс в SOURCES); 0, если клип не из утробы."""
    return getattr(clip, "source", 0)


def felt_of(clip):
    """Что петля тела почувствовала на каждом кадре; [None] * T, если петли не было."""
    f = getattr(clip, "felt", None)
    return [None] * len(clip) if f is None or len(f) != len(clip) else f


def womb_env_clips(rng, n, length=16, skip=SKIP, n_objects=3, loop=None, push_rate=PUSH_RATE):
    """Клипы из Womb-v0 под моторный лепет: кадр через skip шагов среды.
    BodyClip: в .body копия команды и проприоцепция (сердца нет), в .felt — петля тела.
    push_rate — доля клипов с одним толчком извне (такт 2…length−5, сторона случайна)."""
    prng = rng.spawn(1)[0]  # толчки: свой генератор, лепет и тело те же
    out = []
    for _ in range(n):
        push = prng.random() < push_rate
        t0, side = int(prng.integers(2, length - 4)), prng.choice((-1.0, 1.0))
        pushes = {t0: (side * PUSH, 0.0)} if push else None
        e = babble(rng, length, n_objects=n_objects, skip=skip, pushes=pushes, loop=loop)
        prop = e["sensed"].copy()
        prop[:, :2] *= PROPRIO_SCALE
        out.append(_with_body(e["frames"], e["command"], prop, None, True, felt=e["felt"]))
    return out


def drift_clips(rng, n, length=16):
    return [scenes.habituation_clip(rng, n_frames=length) for _ in range(n)]


def _with_body(frames, cmd, prop, heart, keep, source=0, felt=None):
    body = np.zeros((len(frames), BODY_DIM), np.float32)
    if keep:
        if cmd is not None:
            body[:, :N_CMD], body[:, N_CMD : N_CMD + 3] = cmd, prop
        if heart is not None:
            body[:, -1] = heart
    return BodyClip(frames, body, source, felt)


def womb_clips(
    seed,
    n_env=150,
    n_events=300,
    n_drift=150,
    n_waves=150,
    channels=CHANNELS,
    body_dropout=0.5,
    loop=None,
    push_rate=PUSH_RATE,
):
    """Весь опыт утробы для одного сида (сиды утробы не пересекаются с тестовыми стимулами).

    channels: какие каналы входа подавать (см. CHANNELS); "waves" обязателен.
    loop: петля тела плода (его спинной мозг) или None. Что она почувствовала (.felt) —
    не канал входа: идёт наверх по своему пути и при пропуске канала не обнуляется.
    push_rate: доля клипов Womb-v0 с толчком извне (0 — тихий мир: только своё движение).
    """
    assert "waves" in channels and set(channels) <= set(CHANNELS), channels
    rng = np.random.default_rng(10_000 + seed)
    env = womb_env_clips(rng, n_env, loop=loop, push_rate=push_rate)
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
                np.asarray(c),
                cmd if eff else None,
                prop,
                heartbeat(brng, len(c)) if rhy else None,
                keep,
                felt=c.felt,
            )
        )
    for f, src in zip(visual, sources, strict=True):
        keep = brng.random() >= body_dropout
        out.append(_with_body(f, None, None, heartbeat(brng, len(f)) if rhy else None, keep, src))
    return out
