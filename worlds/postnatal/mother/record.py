"""Запись голоса матери под сцены: часы записи и есть часы сцены.

Время сцены считается по числу записанных сэмплов, а не по стенным часам, поэтому
метки слов из расшифровки ложатся на эпизоды без сдвига. Микрофон и экран подаются
снаружи: в CI это фальшивки, у Zephyr — sounddevice и окно matplotlib.

Файлы сессии: session.json (сид, эпизоды, частота, длительность) и voice.wav.
Голос остаётся локально: data/ не в git.
"""

import json
import time
import wave
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from worlds.postnatal.mother import schedule

try:
    import sounddevice
except ImportError:  # ставится только для записи: requirements-mother.txt
    sounddevice = None

RATE = 16_000  # Whisper слушает 16 кГц
BLOCK = 1_600  # 0,1 с


def microphone(rate=RATE, block=BLOCK):
    """Живой микрофон: бесконечный поток блоков int16, моно."""
    if sounddevice is None:
        raise RuntimeError("нет sounddevice: pip install -r requirements-mother.txt")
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


def record(session_dir, seed, episodes, mic, screen, rate=RATE):
    """Пишет голос, пока идут эпизоды; возвращает путь к session.json."""
    session_dir = Path(session_dir)
    session_dir.mkdir(parents=True, exist_ok=True)
    total = episodes[-1].t1
    chunks, n, shown = [], 0, -1
    for block in mic:
        chunks.append(block)
        n += len(block)
        t = n / rate
        ep = schedule.at(episodes, t)
        if ep is None or ep.i != shown:
            screen.show(ep, t, total)
            shown = ep.i if ep else -1
        if t >= total:
            break
    write_wav(session_dir / "voice.wav", np.concatenate(chunks), rate)
    meta = {
        "seed": seed,
        "rate": rate,
        "duration_s": n / rate,
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "audio": "voice.wav",
        "episodes": schedule.to_json(episodes),
    }
    path = session_dir / "session.json"
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    return path


def load(session_dir):
    meta = json.loads((Path(session_dir) / "session.json").read_text())
    return meta, schedule.from_json(meta["episodes"])
