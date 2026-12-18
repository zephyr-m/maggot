"""Расшифровка голоса матери: слова с метками времени (faster-whisper, русский).

Метки слов (word_timestamps) нужны, чтобы привязать слово к эпизоду сцены. VAD
выбрасывает тишину, чтобы Whisper не выдумывал слова в паузах. Модель подаётся
снаружи (в CI — фальшивка); по умолчанию large-v3 на CPU в int8.
Результат — words.json рядом с voice.wav.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

try:
    from faster_whisper import WhisperModel
except ImportError:  # ставится только для расшифровки: requirements-mother.txt
    WhisperModel = None

MODEL = "large-v3"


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


def transcribe(wav, model):
    segments, _ = model.transcribe(str(wav), language="ru", word_timestamps=True, vad_filter=True)
    return [
        Word(w.word.strip(), round(w.start, 3), round(w.end, 3), round(w.probability, 3))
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
