"""Расшифровка голоса матери: слова с метками времени (faster-whisper, русский).

Метки слов (word_timestamps) нужны, чтобы привязать слово к эпизоду сцены. VAD
выбрасывает тишину, чтобы Whisper не выдумывал слова в паузах. Модель подаётся
снаружи (в CI — фальшивка); по умолчанию large-v3 на CPU в int8, вживую — small (ZEP-94).
Подсказка словаря (hotwords) — 22 слова WORDS: их ловит и маленькая модель.
Результат — words.json рядом с voice.wav. Живой режим (record.Listener, ZEP-79) подаёт фразу
массивом с её началом в сессии (offset), и метки ложатся на ту же шкалу, что у записи.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from worlds.postnatal.mother.words import WORDS

try:
    from faster_whisper import WhisperModel
except ImportError:  # ставится только для расшифровки: requirements-mother.txt
    WhisperModel = None

MODEL = "large-v3"  # расшифровка записи: точность важнее скорости
LIVE_MODEL = "small"  # живой разговор на CPU: слово сразу, ~0,5 ГБ памяти
HOTWORDS = " ".join(WORDS)


@dataclass(frozen=True)
class Word:
    text: str
    t0: float
    t1: float
    p: float  # уверенность Whisper в слове


def load_model(size=MODEL):
    if WhisperModel is None:
        raise RuntimeError("нет faster-whisper: pip install -r requirements-mother.txt")
    return WhisperModel(size, device="cpu", compute_type="int8")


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
