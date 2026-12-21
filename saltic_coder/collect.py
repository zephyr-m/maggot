"""Датасет для дообучения из репозиториев Saltic (ZEP-151).

Три вида примеров:
  file    — шапка файла (комментарии --) → весь файл. Шапка в Saltic и есть
            описание задачи, так что это готовые пары «что сделать → код».
  skill   — файл, где тело одного навыка заменено на <ДОПИШИ> → этот навык.
            Учит писать код в контексте своего Box и своих use.
  program — учебная программа (ZEP-152, saltic_coder/programs): задача в виде бенча →
            короткое каноническое решение с выводом через io.show. Только в train.

Код берётся только с HEAD репозиториев: он уже прошёл global-check автора.
Папки с намеренно ошибочным кодом (эталоны ошибок чекера, фикстуры) исключены.

Пример:
    python -m saltic_coder.collect --repos ../saltic ../saltic-soft ../saltic-registry --out data

Доучивание от готового адаптера (ZEP-152): --sample 400 --programs-repeat 3 — учебные программы
трижды и 400 случайных примеров из репозиториев, чтобы не забыть остальное.
"""

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROGRAMS = HERE / "programs" / "tasks.jsonl"
ANSWER_HINT = "Ответь кодом в одном блоке ```saltic```."

# Намеренно ошибочный код: учить на нём нельзя.
EXCLUDE_PARTS = ("/checks/errors/", "/tests/fixtures/", "/.git/", "/.cache/")

SKILL_OPEN = re.compile(r"^(?P<indent>[ \t]*)skill (?P<name>\w+)\([^)]*\)\s*\{\s*$")


def split_header(text):
    """Шапка — подряд идущие строки «--» в начале файла."""
    lines = text.splitlines()
    header = []
    i = 0
    while i < len(lines) and lines[i].startswith("--"):
        header.append(re.sub(r"^-- ?", "", lines[i]))
        i += 1
    return "\n".join(header).strip(), "\n".join(lines[i:]).strip()


def find_skills(text):
    """Навыки с телом: открывающая строка и закрывающая «}» на том же отступе."""
    lines = text.splitlines()
    found = []
    for i, line in enumerate(lines):
        m = SKILL_OPEN.match(line)
        if not m:
            continue
        indent = m.group("indent")
        for j in range(i + 1, len(lines)):
            if lines[j] == indent + "}":
                if j - i >= 2:
                    found.append((m.group("name"), i, j))
                break
            # строка с меньшим отступом раньше закрытия — разметка не та, пропускаем
            if lines[j].strip() and not lines[j].startswith(indent + " ") and lines[j] != indent + "}":
                break
    return found


def fence(code):
    return f"```saltic\n{code.rstrip()}\n```"


def file_example(rel, text, header):
    prompt = f"Напиши файл `{rel}` на Saltic.\n\nЧто он делает (шапка файла):\n{header}\n\n{ANSWER_HINT}"
    return {
        "kind": "file",
        "path": rel,
        "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": fence(text)}],
    }


def window(lines, start, end, before, after):
    """Большой файл: шапка и use целиком, дальше окно вокруг дыры, пропуски — «…»."""
    head = []
    i = 0
    while i < len(lines) and (
        lines[i].startswith("--") or lines[i].startswith("use ") or not lines[i].strip()
    ):
        head.append(lines[i])
        i += 1
    lo = max(i, start - before)
    hi = min(len(lines), end + 1 + after)
    mid = lines[lo : start + 1]
    tail = lines[end:hi]
    return (head + (["…"] if lo > i else []) + mid, tail + (["…"] if hi < len(lines) else []))


def skill_example(rel, text, name, start, end, max_chars):
    lines = text.splitlines()
    indent = SKILL_OPEN.match(lines[start]).group("indent")
    body_indent = indent + "    "
    skill = "\n".join(lines[start : end + 1])
    pre, post = lines[: start + 1], lines[end:]
    before, after = 80, 30
    while len("\n".join(pre + post)) + len(skill) > max_chars - 600 and before > 5:
        pre, post = window(lines, start, end, before, after)
        before, after = before // 2, after // 2
    holed = [*pre, body_indent + "<ДОПИШИ>", *post]
    prompt = (
        f"Файл `{rel}` на Saltic. Допиши тело навыка `{name}` "
        f"на месте <ДОПИШИ>.\n\n{fence(chr(10).join(holed))}\n\n"
        f"Верни навык `{name}` целиком. {ANSWER_HINT}"
    )
    return {
        "kind": "skill",
        "path": rel,
        "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": fence(skill)}],
    }


def program_examples(path):
    """Учебные программы → пары «задача, как в бенче → код». Подсказка та же, что у бенча."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [
        {
            "path": r["solution"],
            "kind": "program",
            "messages": [
                {"role": "user", "content": r["prompt"] + "\n\n" + ANSWER_HINT},
                {
                    "role": "assistant",
                    "content": fence((HERE.parent / r["solution"]).read_text(encoding="utf-8")),
                },
            ],
        }
        for r in rows
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", nargs="+", required=True)
    ap.add_argument("--out", default="data")
    ap.add_argument(
        "--max-chars", type=int, default=10000, help="примеры длиннее пропускаются (≈ max_seq_length)"
    )
    ap.add_argument("--skills-per-file", type=int, default=4)
    ap.add_argument("--eval-share", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--programs", type=Path, default=PROGRAMS, help="учебные программы (tasks.jsonl)")
    ap.add_argument(
        "--programs-repeat", type=int, default=1, help="сколько раз учебные программы идут в train"
    )
    ap.add_argument(
        "--sample", type=int, default=0, help="оставить в train N примеров из репозиториев (0 — все)"
    )
    args = ap.parse_args()

    rnd = random.Random(args.seed)
    seen = set()
    train, evals = [], []
    stats = {
        "files": 0,
        "duplicates": 0,
        "excluded": 0,
        "too_long": 0,
        "no_header": 0,
        "file": 0,
        "skill": 0,
        "program": 0,
        "lines": 0,
    }

    for repo in args.repos:
        root = Path(repo).resolve()
        for path in sorted(root.rglob("*.saltic")):
            posix = "/" + path.relative_to(root.parent).as_posix()
            if any(p in posix for p in EXCLUDE_PARTS):
                stats["excluded"] += 1
                continue
            text = path.read_text(encoding="utf-8", errors="replace").strip()
            digest = hashlib.sha256(text.encode()).hexdigest()
            if not text or digest in seen:
                stats["duplicates"] += 1
                continue
            seen.add(digest)
            stats["files"] += 1
            stats["lines"] += text.count("\n") + 1

            rel = path.relative_to(root.parent).as_posix()
            # разбиение по файлу, а не по примеру: навыки одного файла не утекают в eval
            bucket = evals if int(digest[:8], 16) / 0xFFFFFFFF < args.eval_share else train

            header, code = split_header(text)
            if not header or not code:
                stats["no_header"] += 1
            elif len(text) + len(header) <= args.max_chars:
                bucket.append(file_example(rel, text, header))
                stats["file"] += 1
            else:
                stats["too_long"] += 1

            skills = find_skills(text)
            rnd.shuffle(skills)
            for name, s, e in skills[: args.skills_per_file]:
                ex = skill_example(rel, text, name, s, e, args.max_chars)
                if sum(len(m["content"]) for m in ex["messages"]) > args.max_chars:
                    stats["too_long"] += 1
                    continue
                bucket.append(ex)
                stats["skill"] += 1

    rnd.shuffle(train)
    if args.sample:
        train = train[: args.sample]
    programs = program_examples(args.programs)
    stats["program"] = len(programs)
    train += programs * args.programs_repeat
    rnd.shuffle(train)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("eval", evals)):
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        (out / f"{name}.jsonl").write_text(text, encoding="utf-8")

    chars = sum(len(m["content"]) for r in train for m in r["messages"])
    stats.update(train=len(train), eval=len(evals), train_chars=chars, approx_train_tokens=int(chars / 3))
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2))
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
