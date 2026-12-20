"""Речь матери из командной строки: python -m worlds.postnatal.mother <шаг> ...

  record DIR --seed 1001 --minutes 20   показать сцены и записать голос (нужен микрофон)
  live DIR --seed 1001 --minutes 20     то же вживую: слова сразу, расшифровка и привязка готовы
  transcribe DIR [--model large-v3]     голос → слова с метками (faster-whisper)
  align DIR                             слова → эпизоды и понятия (grounded.json)
  journal ROOT                          часы опыта и речи, слова, бюджет 61 ч (journal.json)

DIR — папка сессии, например data/mother/s001; ROOT — папка всех сессий, data/mother.
"""

import argparse
import json
import sys
from pathlib import Path

from worlds.postnatal.mother import align, journal, record, schedule, transcribe


def live(session_dir, seed, minutes, mic, screen, heard):
    """Живая сессия: запись + слова сразу (heard — record.Listener); в конце words.json и
    grounded.json, как после record → transcribe → align."""
    eps = schedule.make(seed, minutes)
    try:
        record.record(session_dir, seed, eps, mic, screen, listener=heard)
    finally:  # и при раннем выходе: слова и привязка того, что успели сказать (ZEP-131)
        transcribe.save(session_dir, heard.words)
        path = align.save(session_dir, align.align(heard.words, eps))
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m worlds.postnatal.mother")
    sub = ap.add_subparsers(dest="step", required=True)
    r = sub.add_parser("record")
    r.add_argument("dir")
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--minutes", type=float, default=20.0)
    v = sub.add_parser("live")
    v.add_argument("dir")
    v.add_argument("--seed", type=int, required=True)
    v.add_argument("--minutes", type=float, default=20.0)
    v.add_argument("--model", default=transcribe.LIVE_MODEL)
    t = sub.add_parser("transcribe")
    t.add_argument("dir")
    t.add_argument("--model", default=transcribe.MODEL)
    sub.add_parser("align").add_argument("dir")
    sub.add_parser("journal").add_argument("root")
    a = ap.parse_args(argv)
    if a.step in ("record", "live"):
        a.dir = str(journal.fresh(a.dir))  # прошлую сессию не затираем (ZEP-131)

    if a.step == "record":
        left = journal.check_budget(Path(a.dir).parent, a.minutes)
        eps = schedule.make(a.seed, a.minutes)
        path = record.record(a.dir, a.seed, eps, record.microphone(), record.Screen())
        print(f"{path}: {len(eps)} эпизодов, бюджета останется {left:.2f} ч")
    elif a.step == "live":
        left = journal.check_budget(Path(a.dir).parent, a.minutes)
        heard = record.Listener(
            transcribe.load_model(a.model), hear=lambda w: print(w.text, end=" ", flush=True)
        )
        live(a.dir, a.seed, a.minutes, record.microphone(), record.Screen(), heard)
        print(f"{a.dir}: живая сессия сохранена, бюджета останется {left:.2f} ч")
    elif a.step == "transcribe":
        words = transcribe.transcribe(Path(a.dir) / "voice.wav", transcribe.load_model(a.model))
        print(f"{transcribe.save(a.dir, words)}: {len(words)} слов")
    elif a.step == "align":
        _, eps = record.load(a.dir)
        tokens = align.align(transcribe.load(a.dir), eps)
        print(
            f"{align.save(a.dir, tokens)}: {len(tokens)} токенов, {len(align.scene_pairs(tokens))} пар «слово — сцена»"
        )
    else:
        j = journal.journal(a.root)
        out = Path(a.root) / "journal.json"
        out.write_text(json.dumps(j, ensure_ascii=False, indent=1))
        tot = j["total"]
        print(
            f"{out}: опыт {tot['experience_h']:.2f} ч, речь {tot['speech_h']:.2f} ч, "
            f"{tot['n_words']} слов, бюджета осталось {tot['budget_left_h']:.2f} ч"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
