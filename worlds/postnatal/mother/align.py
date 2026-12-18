"""Привязка слов матери к сцене: поток слов H5 и пары «слово — сцена» H4.

Слово относится к эпизоду, который шёл в момент слова. Мать говорит чуть позже, чем
видит, поэтому середина слова сдвигается назад на LAG секунд. Целевое слово (понятие
из 22) «в кадре», если это понятие есть в эпизоде; иначе мать говорит о том, чего
не видно, и такая пара для H4 не годится (как и у ребёнка, слово без референта).
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from worlds.postnatal.mother import schedule
from worlds.postnatal.mother.words import concept, tokenize

LAG = 0.3  # с: от взгляда до слова


@dataclass(frozen=True)
class Token:
    text: str
    t: float  # середина слова, секунды записи
    episode: int  # -1: вне сессии
    concept: str | None
    in_view: bool


def align(words, episodes, lag=LAG):
    out = []
    for w in words:
        mid = (w.t0 + w.t1) / 2
        ep = schedule.at(episodes, max(mid - lag, 0.0))
        for tok in tokenize(w.text):
            c = concept(tok)
            out.append(
                Token(
                    tok,
                    round(mid, 3),
                    ep.i if ep else -1,
                    c,
                    c is not None and ep is not None and c in ep.concepts,
                )
            )
    return out


def token_stream(tokens):
    """Поток H5: те же токены в том же порядке для «Опарыша» и «только текста», без сцен."""
    return [t.text for t in tokens]


def scene_pairs(tokens):
    """Пары H4: (понятие, номер эпизода) для целевых слов, сказанных о том, что в кадре."""
    return [(t.concept, t.episode) for t in tokens if t.in_view]


def save(session_dir, tokens):
    path = Path(session_dir) / "grounded.json"
    path.write_text(json.dumps([asdict(t) for t in tokens], ensure_ascii=False, indent=0))
    return path


def load(session_dir):
    return [Token(**r) for r in json.loads((Path(session_dir) / "grounded.json").read_text())]
