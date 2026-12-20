"""Голос и ухо младенца (ZEP-102, питч world3d шаг 6, Г3 «а»): голосовой тракт VocalTractLab.

Готовое: VocalTractLab (Birkholz) — артикуляторный синтезатор, тракт меряется параметрами языка,
губ, челюсти; `set_anatomy_from_age(6)` — тракт шестимесячного. Голос — поза тракта во времени:
POSES поз за SAY секунд, между ними плавный переход. Свободны FREE из 19 параметров тракта (без
нёбной занавески и боков языка — их младенец ещё не ведёт). Голосовые складки — как у взрослого
модального голоса (форма «modal»), высоту поднимает детская анатомия.

Ухо (`ear`) одно на свой голос и на мамин: лог-мел 20 полос по звучащим кадрам, кусок делится на
POSES частей, в каждой — форма спектра без средней громкости. Мама — пока синтез речи espeak-ng
(русский) вместо голоса Zephyr: слово один раз пишется в .cache/voice/ и дальше берётся оттуда.
"""

import atexit
import subprocess
import wave
from functools import cache
from pathlib import Path

import numpy as np
import vocaltractlab_cython as vtl
from scipy.signal import resample_poly
from vocaltractlab_cython import VocalTractLabApi

CACHE = Path(__file__).resolve().parents[2] / ".cache" / "voice"
AGE = 6  # месяцев: анатомия тракта (vtl.set_anatomy_from_age)
FREE = (0, 1, 3, 4, 5, 8, 9, 10, 11, 12, 13, 14, 15)  # свободные параметры тракта
POSES = 3  # поз в одном слове
SAY = 0.45  # с на слово
SR = 44100  # Гц, звук VocalTractLab
EAR_SR = 16000  # Гц, ухо
BANDS = 20  # полос лог-мела
WIN, HOP = 400, 160  # окно и шаг уха, отсчётов (25 и 10 мс)
VOICED = 0.01  # кадр звучит: энергия больше доли от самого громкого
MOTHER_RATE = 120  # слов в минуту, espeak-ng: медленная речь к ребёнку


@cache
def tract():
    """Детский тракт: (низ, верх, покой) свободных параметров и голосовые складки «modal».

    Формы тракта читаются до смены анатомии (после неё VocalTractLab их теряет). После смены
    анатомии vtlClose падает на выходе — закрытие при выходе снимаем, процесс закроет сам."""
    folds = np.asarray(vtl.get_shape("modal", "glottis"))
    vtl.set_anatomy_from_age(AGE, True)
    atexit.unregister(VocalTractLabApi._close)
    info = vtl.get_param_info("tract")
    lo, hi, rest = (np.array([p[k] for p in info]) for k in ("min", "max", "standard"))
    return lo[list(FREE)], hi[list(FREE)], rest, folds


def babble(rng):
    """Случайные позы слова: POSES × len(FREE) внутри границ тракта."""
    lo, hi, _, _ = tract()
    return lo + rng.random((POSES, len(FREE))) * (hi - lo)


def nudge(poses, rng, step):
    """Позы рядом: сдвиг на долю step от размаха каждого параметра."""
    lo, hi, _, _ = tract()
    return np.clip(poses + rng.normal(0.0, step, poses.shape) * (hi - lo), lo, hi)


def say(poses, seconds=SAY):
    """Звук слова (SR Гц) длиной seconds из поз: переход между позами по времени, остальное — в покое."""
    _, _, rest, folds = tract()
    n = int(seconds * vtl.get_constants()["sr_internal"])
    shape = np.tile(rest, (n, 1))
    t = np.linspace(0.0, 1.0, n)
    knots = np.linspace(0.0, 1.0, len(poses))
    for j, k in enumerate(FREE):
        shape[:, k] = np.interp(t, knots, poses[:, j])
    return np.asarray(vtl.synth_block(shape, np.tile(folds, (n, 1))))


def _mel(n, sr):
    """Треугольные фильтры лог-мела BANDS × (n // 2 + 1) от 150 Гц до 6 кГц."""
    f = np.fft.rfftfreq(n, 1.0 / sr)
    mel = np.linspace(*(2595 * np.log10(1 + np.array([150.0, 6000.0]) / 700)), BANDS + 2)
    hz = 700 * (10 ** (mel / 2595) - 1)
    up = (f - hz[:-2, None]) / (hz[1:-1, None] - hz[:-2, None])
    down = (hz[2:, None] - f) / (hz[2:, None] - hz[1:-1, None])
    return np.clip(np.minimum(up, down), 0.0, None)


def ear(audio, sr):
    """Что слышит ухо: POSES × BANDS, форма спектра звучащих частей (нули, если тишина)."""
    a = resample_poly(np.asarray(audio, float), EAR_SR, sr)
    frames = np.array([a[i : i + WIN] * np.hanning(WIN) for i in range(0, len(a) - WIN, HOP)])
    if not len(frames):
        return np.zeros((POSES, BANDS))
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    energy = power.sum(1)
    on = energy > energy.max() * VOICED
    if on.sum() < POSES:
        return np.zeros((POSES, BANDS))
    logmel = np.log(power[on] @ _mel(WIN, EAR_SR).T + 1e-9)
    parts = np.array([p.mean(0) for p in np.array_split(logmel, POSES)])
    return parts - parts.mean(1, keepdims=True)


def hear(poses, seconds=SAY):
    """Сказал (длиной seconds) и услышал себя."""
    return ear(say(poses, seconds), SR)


def mother(word):
    """Слово мамы на слух: espeak-ng по-русски, wav кэшируется в CACHE."""
    path = CACHE / f"{word}.wav"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        cmd = ["espeak-ng", "-v", "ru", "-s", str(MOTHER_RATE), word, "-w", str(path)]
        subprocess.run(cmd, check=True, capture_output=True)
    with wave.open(str(path)) as w:
        audio = np.frombuffer(w.readframes(w.getnframes()), np.int16) / 32768.0
        return ear(audio, w.getframerate())
