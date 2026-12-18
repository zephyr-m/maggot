"""Речь матери из командной строки: python -m worlds.postnatal.mother <шаг> ...

  record DIR --seed 1001 --minutes 20   показать сцены и записать голос (нужен микрофон)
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


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m worlds.postnatal.mother")
    sub = ap.add_subparsers(dest="step", required=True)
    r = sub.add_parser("record")
    r.add_argument("dir")
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--minutes", type=float, default=20.0)
    t = sub.add_parser("transcribe")
    t.add_argument("dir")
    t.add_argument("--model", default=transcribe.MODEL)
    sub.add_parser("align").add_argument("dir")
    sub.add_parser("journal").add_argument("root")
    a = ap.parse_args(argv)

    if a.step == "record":
        left = journal.check_budget(Path(a.dir).parent, a.minutes)
        eps = schedule.make(a.seed, a.minutes)
        path = record.record(a.dir, a.seed, eps, record.microphone(), record.Screen())
        print(f"{path}: {len(eps)} эпизодов, бюджета останется {left:.2f} ч")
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
