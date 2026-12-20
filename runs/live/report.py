"""Чему Maggot научился (ZEP-125): жизненные показатели живого режима и отчёт по файлу жизни.

python -m runs.live.report data/mother — день жизни, когда записано, какие слова знает и как
узнаёт каждое (вероятность верного слова среди 22 к сцене, где мама его называла), как близко
повторяет (расстояние до твоего слова, меньше — ближе), тяга к маме. То же — панель «Жизнь» в окне.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from heads.binding import TAU
from heads.subconscious import UPPER
from runs.live.life import Life, LifeError
from worlds.postnatal.mother.words import WORDS


def _probs(head, scene):
    s = np.array([head.match(w, [scene])[0] for w in WORDS]) / TAU
    e = np.exp(s - s.max())
    return e / e.sum()


def known(head):
    """Слово → как узнаёт его к сценам, где мама его называла (среднее по памяти пар)."""
    if head is None:
        return {}
    names = {i: w for w, i in head.vocab.items()}
    if getattr(head, "proto", None):  # прототип сцены каждого слова за всю жизнь (ZEP-139)
        protos = {names[i]: total / n for i, (total, n) in head.proto.items() if names[i] in WORDS}
        seen = {w: float(_probs(head, x)[WORDS.index(w)]) for w, x in protos.items()}
        return dict(sorted(seen.items(), key=lambda kv: -kv[1]))
    seen = {}
    for ids, scene in head.memory:
        p = _probs(head, scene)
        for i in ids:
            w = names[i]
            if w in WORDS:
                seen.setdefault(w, []).append(float(p[WORDS.index(w)]))
    return {w: float(np.mean(v)) for w, v in sorted(seen.items(), key=lambda kv: -np.mean(kv[1]))}


def _sleep(sleep):
    """Строка сна (ZEP-134): спит или давление и порог."""
    if sleep is None:
        return ""
    if sleep.asleep:
        return "**Спит 😴**"
    return f"**Давление сна:** {sleep.level:.2f} (уснёт у {UPPER:.2f}; поспал днём: {sleep.naps})"


def feels(now):
    """Что чувствует сейчас (Room3D.now: пульс и фокус) — строки панели; None — нет 3D-комнаты."""
    if not now:
        return []
    lines = ["**Ведёт:** сознание (фокус и рабочая память — у него всегда)"]
    if now.get("focus"):
        lines.append(f"**Фокус:** {now['focus']}" + (" — мама показала 👉" if now.get("pointed") else ""))
    if "surprise" in now:
        lines += [
            f"**Удивление:** {now['surprise']:.2f} (1 — как обычно)",
            f"**Любопытство:** {now['curiosity']:.2f} (учится на том, что видит; 0 — нечему)",
            f"**Скука:** {now['boredom']:.2f} (1 — всё привычно, хочется нового)",
        ]
    return lines


def vitals(life, voice=None, now=None):
    """Показатели жизни одним текстом (markdown). voice — {слово: расстояние последнего повтора};
    now — что чувствует сейчас (Room3D.now)."""
    parts = life.parts
    words = known(parts.get("consciousness/words"))
    longing = parts.get("subconscious/longing")
    lines = [
        "**2D — без записи** (жизнь только читается)" if life.readonly else "",
        f"**День жизни:** {life.age + (1 if life.session else 0)}",
        f"**Записано:** {life.saved or 'ещё нет'}",
        f"**Тяга к маме:** {longing.level:.2f}" if longing is not None else "",
        _sleep(parts.get("subconscious/sleep")),
        *feels(now),
        f"**Слов узнаёт:** {len(words)} из {len(WORDS)} (случайно — {100 / len(WORDS):.0f} %)",
        *(f"- {w} — {p * 100:.0f} %" for w, p in list(words.items())[:8]),
    ]
    skill = parts.get("consciousness/voice")
    if skill is not None:
        lines.append(f"**Повторял слов:** {len(skill.best)}, похвалила за {len(skill.praised)}")
        lines += [
            f"- {w} — {d:.2f} до твоего" for w, d in sorted((voice or {}).items(), key=lambda kv: kv[1])[:8]
        ]
    return "\n\n".join(line for line in lines if line)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m runs.live.report")
    ap.add_argument("root", help="папка сессий, например data/mother")
    a = ap.parse_args(argv)
    folder = Path(a.root) / "life"
    if not (folder / "life.npz").exists():
        print(f"жизни в {folder} ещё нет: он не родился", file=sys.stderr)
        return 1
    try:
        life = Life.open(a.root, None)
    except LifeError as e:
        print(e, file=sys.stderr)
        return 1
    print(vitals(life).replace("**", ""))
    for d in life.days:
        night = d.get("night", {})
        print(f"день {d['day']}: {d['session']}, {d['minutes']:.1f} мин, ночь: {night}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
