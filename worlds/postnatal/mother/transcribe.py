"""Расшифровка голоса матери: слова с метками времени (faster-whisper, русский).

Метки слов (word_timestamps) нужны, чтобы привязать слово к эпизоду сцены. VAD
выбрасывает тишину, чтобы Whisper не выдумывал слова в паузах. Модель подаётся
снаружи (в CI — фальшивка); по умолчанию large-v3, вживую — small (ZEP-94); на карте NVIDIA — CUDA в
int8_float16, иначе CPU в int8 (device, ZEP-143).
Подсказка словаря (hotwords) — 22 слова WORDS: их ловит и маленькая модель.
Результат — words.json рядом с voice.wav. Живой режим (record.Listener, ZEP-79) подаёт фразу
массивом с её началом в сессии (offset), и метки ложатся на ту же шкалу, что у записи.
"""

import ctypes
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from worlds.postnatal.mother.words import WORDS

try:
    from faster_whisper import WhisperModel
except ImportError:  # ставится только для расшифровки: группа mother (pyproject.toml)
    WhisperModel = None

MODEL = "large-v3"  # расшифровка записи: точность важнее скорости
LIVE_MODEL = "small"  # живой разговор на CPU: слово сразу, ~0,5 ГБ памяти
HOTWORDS = " ".join(WORDS)
NVIDIA = Path("/proc/driver/nvidia/version")  # есть, когда драйвер NVIDIA загружен
CUDA_LIBS = ("libcublas.so.12", "libcudnn_ops.so.9")  # их ищет CTranslate2 на CUDA (группа gpu)


@dataclass(frozen=True)
class Word:
    text: str
    t0: float
    t1: float
    p: float  # уверенность Whisper в слове


def device():
    """Где считать Whisper (ZEP-143): (устройство, точность, почему). CUDA — если загружен драйвер
    NVIDIA и грузятся cuBLAS и cuDNN группы gpu; без них CUDA роняла бы процесс посреди разговора."""
    if not NVIDIA.exists():
        return "cpu", "int8", "нет драйвера NVIDIA"
    for lib in CUDA_LIBS:
        try:
            ctypes.CDLL(lib)
        except OSError:
            return "cpu", "int8", f"не грузится {lib}: uv sync --group gpu и путь в LD_LIBRARY_PATH"
    return "cuda", "int8_float16", "карта NVIDIA"


def load_model(size=MODEL):
    if WhisperModel is None:
        raise RuntimeError("нет faster-whisper: uv sync --frozen --group mother")
    where, compute, _ = device()
    return WhisperModel(size, device=where, compute_type=compute)


def transcribe(wav, model, offset=0.0):
    """wav — путь к файлу или фраза (float32, 16 кГц); offset — её начало в сессии, с."""
    audio = wav if hasattr(wav, "dtype") else str(wav)
    segments, _ = model.transcribe(
        audio, language="ru", word_timestamps=True, vad_filter=True, hotwords=HOTWORDS
    )
    return [
        Word(w.word.strip(), round(offset + w.start, 3), round(offset + w.end, 3), round(w.probability, 3))
        for s in segments
        for w in s.words
        if w.word.strip()
    ]


def save(session_dir, words):
    path = Path(session_dir) / "words.json"
    path.write_text(json.dumps([asdict(w) for w in words], ensure_ascii=False, indent=0))
    return path


def load(session_dir):
    return [Word(**r) for r in json.loads((Path(session_dir) / "words.json").read_text())]
