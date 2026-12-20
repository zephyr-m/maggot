"""Журнал речи матери: часы опыта и речи, число слов, встречи 22 слов, бюджет H4.

Бюджет H4 (prereg §6.1): не больше 61 ч опыта после рождения, в которые входит речь
матери. Опыт сессии — вся её длительность (сцены идут и в паузах речи); речь — сумма
длительностей слов. Бюджет считается накопленно по всем сессиям в папке.
"""

import json
from collections import Counter
from pathlib import Path

from worlds.postnatal.mother import align, record, transcribe
from worlds.postnatal.mother.words import WORDS

BUDGET_H = 61.0


def fresh(session_dir):
    """Папка для новой сессии: эта, если в ней ещё нет записи, иначе следующая свободная sNNN рядом
    (ZEP-131: повторный запуск с той же папкой затирал прошлый день)."""
    path = Path(session_dir)
    if not (path / "session.json").exists():
        return path
    taken = {p.name for p in path.parent.iterdir()}
    return next(path.parent / f"s{i:03d}" for i in range(1, 10_000) if f"s{i:03d}" not in taken)


def session_stats(session_dir):
    meta, _ = record.load(session_dir)
    words = transcribe.load(session_dir)
    tokens = align.load(session_dir)
    said = Counter(t.concept for t in tokens if t.concept)
    seen = Counter(t.concept for t in tokens if t.in_view)
    return {
        "session": Path(session_dir).name,
        "seed": meta["seed"],
        "experience_h": meta["duration_s"] / 3600,
        "speech_h": sum(w.t1 - w.t0 for w in words) / 3600,
        "n_words": len(tokens),
        "said": {w: said[w] for w in WORDS},
        "in_view": {w: seen[w] for w in WORDS},
    }


def sessions(root):
    """Папки сессий, где уже есть привязка слов (grounded.json), по имени."""
    return sorted(p.parent for p in Path(root).glob("*/grounded.json"))


def journal(root):
    rows = [session_stats(s) for s in sessions(root)]
    total = {
        "experience_h": sum(r["experience_h"] for r in rows),
        "speech_h": sum(r["speech_h"] for r in rows),
        "n_words": sum(r["n_words"] for r in rows),
        "in_view": {w: sum(r["in_view"][w] for r in rows) for w in WORDS},
    }
    total["budget_left_h"] = BUDGET_H - total["experience_h"]
    return {"budget_h": BUDGET_H, "sessions": rows, "total": total}


def save(root):
    """Журнал всех сессий — в root/journal.json (после каждой живой сессии сам, ZEP-139). Путь."""
    out = Path(root) / "journal.json"
    out.write_text(json.dumps(journal(root), ensure_ascii=False, indent=1))
    return out


def recorded_h(root):
    """Часы опыта всех записанных сессий, даже ещё не расшифрованных."""
    return sum(json.loads(p.read_text())["duration_s"] for p in Path(root).glob("*/session.json")) / 3600


def check_budget(root, minutes):
    """Перед записью: новая сессия не должна вывести опыт за 61 ч."""
    after = recorded_h(root) + minutes / 60
    if after > BUDGET_H:
        raise ValueError(f"бюджет H4: после сессии было бы {after:.2f} ч опыта > {BUDGET_H} ч")
    return BUDGET_H - after
