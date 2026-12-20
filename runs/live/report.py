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
    lines = ["**Ведёт:** сознание" + (f" — {now['lead']}" if now.get("lead") else "")]
    if now.get("focus"):
        lines.append(f"**Фокус:** {now['focus']}" + (" — мама показала 👉" if now.get("pointed") else ""))
    if "surprise" in now:
        lines += [
            f"**Удивление:** {now['surprise']:.2f} (1 — как обычно)",
            f"**Любопытство:** {now['curiosity']:.2f} (учится на том, что видит; 0 — нечему)",
            f"**Скука:** {now['boredom']:.2f} (1 — всё привычно, хочется нового)",
        ]
    return lines


LOOK = {  # УЗИ живого (ZEP-142): веха → (подпись, метрика, шанс или None, единица)
    "2.2": ("слова: верная сцена", "acc_pp", "chance_pp", " %"),
    "2.3": ("зрение: понятие по виду", "vision_pp", "chance_pp", " %"),
    "2.8": ("голос: ближе лепета", "closer_share", None, ""),
    "2.9": ("постоянство: удивление невозможному", "surprise_ratio", None, "×"),
}


def checked(life):
    """Строки последнего УЗИ живого (журнал дня, runs/live/checkup.py): числа без порогов."""
    day = next((d for d in reversed(life.days) if "checkup" in d), None)
    if day is None:
        return []
    lines = [f"**УЗИ живого (день {day['day']}, без порогов):**"]
    for name, (what, key, chance, unit) in LOOK.items():
        got = day["checkup"].get(name, {})
        if "metrics" in got:
            tail = f" (случайно — {got[chance]:.0f}{unit})" if chance else ""
            lines.append(f"- {name} {what} — {got['metrics'][key]:.2f}{unit}{tail}")
        else:
            lines.append(
                f"- {name} {what} — {'⚠️ ' + got['error'] if 'error' in got else got.get('skip', 'нет')}"
            )
    return lines


def vitals(life, voice=None, now=None):
    """Показатели жизни одним текстом (markdown). voice — {слово: расстояние последнего повтора};
    now — что чувствует сейчас (Room3D.now)."""
    words = known(life.get("consciousness/words"))
    longing = life.get("subconscious/longing")
    lines = [
        "**2D — без записи** (жизнь только читается)" if life.readonly else "",
        f"**День жизни:** {life.age + (1 if life.session else 0)}",
        f"**Записано:** {life.saved or 'ещё нет'}",
        f"**Тяга к маме:** {longing.level:.2f}" if longing is not None else "",
        _sleep(life.get("subconscious/sleep")),
        *feels(now),
        f"**Слов узнаёт:** {len(words)} из {len(WORDS)} (случайно — {100 / len(WORDS):.0f} %)",
        *(f"- {w} — {p * 100:.0f} %" for w, p in list(words.items())[:8]),
    ]
    skill = life.get("consciousness/voice")
    if skill is not None:
        lines.append(f"**Повторял слов:** {len(skill.best)}, похвалила за {len(skill.praised)}")
        lines += [
            f"- {w} — {d:.2f} до твоего" for w, d in sorted((voice or {}).items(), key=lambda kv: kv[1])[:8]
        ]
    lines += checked(life)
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
