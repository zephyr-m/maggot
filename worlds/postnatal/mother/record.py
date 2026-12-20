"""Запись голоса матери под сцены: часы записи и есть часы сцены.

Время сцены считается по числу записанных сэмплов, а не по стенным часам, поэтому
метки слов из расшифровки ложатся на эпизоды без сдвига. Микрофон и экран подаются
снаружи: в CI это фальшивки, у Zephyr — sounddevice и окно matplotlib.

Файлы сессии: session.json (сид, эпизоды, частота, длительность) и voice.wav.
Голос остаётся локально: data/ не в git.

Живой режим (ZEP-79): та же запись, но фраза за фразой сразу идёт в Whisper (Listener): мать
просто говорит, слова с метками сессии слышны сразу, а сессия сохраняется в том же виде, что у
записи, поэтому привязка, журнал, бюджет 61 ч и проверка слов 2.2/H4 идут на ней же. Конец фразы —
пауза по VAD Silero из faster-whisper (как в whisper_streaming, Macháček et al. 2023).
"""

import json
import time
import wave
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from worlds.postnatal.mother import schedule, transcribe

try:
    import sounddevice
except ImportError:  # ставится только для записи: группа mother (pyproject.toml)
    sounddevice = None

RATE = 16_000  # Whisper слушает 16 кГц
BLOCK = 1_600  # 0,1 с
PAUSE = 0.6  # с тишины после речи: фраза кончилась, в Whisper
LONGEST = 15.0  # с: длиннее фраза уходит в Whisper и без паузы
EVERY = 5  # блоков между проверками VAD (0,5 с)


def microphone(rate=RATE, block=BLOCK):
    """Живой микрофон: бесконечный поток блоков int16, моно."""
    if sounddevice is None:
        raise RuntimeError("нет sounddevice: uv sync --frozen --group mother")
    with sounddevice.InputStream(samplerate=rate, channels=1, dtype="int16", blocksize=block) as stream:
        while True:
            data, _ = stream.read(block)
            yield data[:, 0].copy()


class Screen:
    """Окно для матери: что на сцене и сколько осталось."""

    def __init__(self):
        plt.ion()
        self.fig = plt.figure("Опарыш: речь матери", figsize=(9, 5))
        self.fig.patch.set_facecolor("black")
        self.text = self.fig.text(0.5, 0.55, "", ha="center", va="center", color="white", fontsize=40)
        self.clock = self.fig.text(0.5, 0.1, "", ha="center", color="gray", fontsize=14)

    def show(self, episode, t, total):
        self.text.set_text(episode.caption().replace(": ", "\n") if episode else "конец")
        self.clock.set_text(f"{t / 60:.1f} / {total / 60:.1f} мин")
        plt.pause(0.001)


def write_wav(path, samples, rate=RATE):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.asarray(samples, np.int16).tobytes())


def silero(audio, rate=RATE):
    """Где в audio (float32) речь: [(начало, конец)] в секундах; VAD Silero из faster-whisper."""
    from faster_whisper.vad import get_speech_timestamps  # noqa: PLC0415 — только у того, кто говорит

    return [(s["start"] / rate, s["end"] / rate) for s in get_speech_timestamps(audio, sampling_rate=rate)]


class Listener:
    """Живой режим: копит блоки, на паузе отдаёт фразу в Whisper; слова — в words и в hear."""

    def __init__(self, model, hear=print, rate=RATE, speech=silero):
        self.model, self.hear, self.rate, self.speech = model, hear, rate, speech
        self.buf, self.t0, self.words = [], 0.0, []  # блоки фразы, её начало в сессии, слова сессии

    def __call__(self, block):
        self.buf.append(np.asarray(block, np.float32) / 32768)
        if len(self.buf) % EVERY:
            return
        audio = np.concatenate(self.buf)
        dur, said = len(audio) / self.rate, self.speech(audio, self.rate)
        if not said and dur >= PAUSE:  # тишина: фразы нет, сдвигаем начало
            self._next(dur)
        elif said and (dur - said[-1][1] >= PAUSE or dur >= LONGEST):
            self._phrase(audio)

    def _phrase(self, audio):
        words = transcribe.transcribe(audio, self.model, offset=self.t0)
        self.words += words
        for w in words:
            self.hear(w)
        self._next(len(audio) / self.rate)

    def _next(self, dur):
        self.buf, self.t0 = [], self.t0 + dur

    def close(self):
        """Конец сессии: недоговорённое — в Whisper."""
        if self.buf:
            audio = np.concatenate(self.buf)
            if self.speech(audio, self.rate):
                self._phrase(audio)


def record(session_dir, seed, episodes, mic, screen, rate=RATE, listener=None):
    """Пишет голос, пока идут эпизоды; listener — живой режим (слова сразу). Путь к session.json."""
    session_dir = Path(session_dir)
    session_dir.mkdir(parents=True, exist_ok=True)
    total = episodes[-1].t1
    chunks, n, shown = [], 0, -1
    try:  # Ctrl+C или сбой посреди сессии: записанное всё равно ложится на диск (ZEP-131)
        for block in mic:
            chunks.append(block)
            n += len(block)
            if listener is not None:
                listener(block)
            t = n / rate
            ep = schedule.at(episodes, t)
            if ep is None or ep.i != shown:
                screen.show(ep, t, total)
                shown = ep.i if ep else -1
            if t >= total:
                break
    finally:
        if listener is not None:
            listener.close()
        _write(session_dir, seed, episodes, chunks, n, rate)
    return session_dir / "session.json"


def _write(session_dir, seed, episodes, chunks, n, rate):
    """voice.wav и session.json того, что успели записать."""
    write_wav(session_dir / "voice.wav", np.concatenate(chunks) if chunks else np.zeros(0, np.int16), rate)
    meta = {
        "seed": seed,
        "rate": rate,
        "duration_s": n / rate,
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "audio": "voice.wav",
        "episodes": schedule.to_json(episodes),
    }
    (session_dir / "session.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))


def load(session_dir):
    meta = json.loads((Path(session_dir) / "session.json").read_text())
    return meta, schedule.from_json(meta["episodes"])
