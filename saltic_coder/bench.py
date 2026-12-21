"""Бенч Saltic (ZEP-151): задача → код модели → компилятор → запуск → сверка вывода.

Судят только компилятор и вывод программы, человек ничего не оценивает. На каждую задачу
n ответов: pass@1, pass@k, доля скомпилированных и согласие (самосогласованность) — у какой
доли ответов вывод совпал с самым частым. Высокое согласие при провале — модель уверенно
ошибается; низкое — место трудное, сюда докидывать данные.

    python -m saltic_coder.bench --self-test --compiler "$(tools/install_saltic.sh)"
    python -m saltic_coder.bench --url http://localhost:8080/v1 --compiler .cache/saltic/saltic

Компилятор — обёртка tools/install_saltic.sh (сама задаёт SALTIC_HOME) или bootstrap/saltic
из клона языка, тогда --saltic-home <клон>. Из кода: from saltic_coder.bench import run.
"""

import argparse
import collections
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = HERE / "bench" / "tasks.jsonl"
# учебные программы (ZEP-152): задача → каноническое решение, тот же формат, что у бенча
PROGRAMS = HERE / "programs" / "tasks.jsonl"
ANSWER_HINT = "Ответь кодом в одном блоке ```saltic```."
FENCE = re.compile(r"```(?:saltic)?[ \t]*\n(.*?)```", re.DOTALL)
HEAP = "268435456"
NOISE = ("архитектор", "toolchain")  # советы и ход сборки компилятора, не ошибки


def extract_code(text):
    """Код из первого блока ```saltic```; блок не закрыт (ответ оборвался по длине) — всё после
    открывающих кавычек; блока нет — весь ответ."""
    m = FENCE.search(text)
    if m:
        return m.group(1).strip() + "\n"
    opened = re.match(r"\s*```(?:saltic)?[ \t]*\n", text)
    return (text[opened.end() :] if opened else text).strip() + "\n"


def normalize(out):
    return "\n".join(line.rstrip() for line in out.strip().splitlines())


def judge(code, expected, compiler, workdir, saltic_home=None):
    """Собрать и запустить код → (собрался, вывод совпал, вывод или ошибка)."""
    src, binary = Path(workdir) / "task.saltic", Path(workdir) / "task"
    src.write_text(code, encoding="utf-8")
    binary.unlink(missing_ok=True)
    env = os.environ | ({"SALTIC_HOME": str(saltic_home)} if saltic_home else {})
    compiler = Path(compiler).resolve()  # запуск идёт из другой папки
    try:
        c = subprocess.run(
            [str(compiler), str(src), str(binary), HEAP, "x86_64"],
            cwd=saltic_home or workdir,
            env=env,
            capture_output=True,
            encoding="utf-8",
            errors="replace",  # компилятор режет русский текст посреди символа
            timeout=120,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, False, "compile timeout"
    if c.returncode or not binary.exists():
        err = [line for line in (c.stdout + c.stderr).splitlines() if not line.startswith(NOISE)]
        return False, False, "\n".join(err)[:400]
    try:
        r = subprocess.run(
            [str(binary)], capture_output=True, encoding="utf-8", errors="replace", timeout=10, check=False
        )
    except subprocess.TimeoutExpired:
        return True, False, "run timeout"
    out = normalize(r.stdout)
    return True, out == normalize(expected), out


def pass_at_k(n, c, k):
    """Несмещённая оценка pass@k (Chen et al., 2021, HumanEval)."""
    if n - c < k:
        return 1.0
    return 1.0 - math.prod(1.0 - k / i for i in range(n - c + 1, n + 1))


def load_tasks(path=TASKS, rung=None):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    tasks = [json.loads(line) for line in lines if line.strip()]
    return [t for t in tasks if rung is None or t["rung"] == rung]


def prompt(task):
    return task["prompt"] + "\n\n" + ANSWER_HINT


def _row(task, answers, results, k):
    passed = sum(r[1] for r in results)
    outs = [r[2] for r in results if r[0]]
    agree = collections.Counter(outs).most_common(1)[0][1] / len(results) if outs else 0.0
    return {
        "id": task["id"],
        "rung": task["rung"],
        "n": len(results),
        "compiled": sum(r[0] for r in results),
        "passed": passed,
        "pass@1": passed / len(results),
        f"pass@{k}": pass_at_k(len(results), passed, k),
        "agreement": agree,
        "first_failure": next((r[2] for r in results if not r[1]), None),
        "first_answer": answers[0] if answers else "",
    }


def run(generate, compiler, *, saltic_home=None, n=1, k=1, rung=None, report=None, log=print, tasks=TASKS):
    """generate(prompt, n) -> список из n ответов модели. → (сводка, строки по задачам)."""
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for t in load_tasks(tasks, rung=rung):
            answers = generate(prompt(t), n)
            results = [
                judge(extract_code(a), t["expected_stdout"], compiler, tmp, saltic_home) for a in answers
            ]
            row = _row(t, answers, results, k)
            rows.append(row)
            log(
                f"{'✓' if row['passed'] else '✗'} {t['id']:<20} pass {row['passed']}/{row['n']}  "
                f"компиляция {row['compiled']}/{row['n']}  согласие {row['agreement']:.2f}"
            )
    total = len(rows) or 1
    summary = {
        "tasks": len(rows),
        "pass@1": sum(r["pass@1"] for r in rows) / total,
        f"pass@{k}": sum(r[f"pass@{k}"] for r in rows) / total,
        "compile_rate": sum(r["compiled"] for r in rows) / max(1, sum(r["n"] for r in rows)),
        "solved": sum(1 for r in rows if r["passed"]),
    }
    log(json.dumps(summary, ensure_ascii=False, indent=2))
    if report:
        Path(report).parent.mkdir(parents=True, exist_ok=True)
        body = {"summary": summary, "tasks": rows}
        Path(report).write_text(json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary, rows


def references(tasks=TASKS):
    """«Модель», которая отвечает эталонным решением задачи (санити бенча и учебных программ)."""
    by_prompt = {
        prompt(t): (HERE.parent / t["solution"]).read_text(encoding="utf-8") for t in load_tasks(tasks)
    }

    def generate(task_prompt, n):
        return [by_prompt[task_prompt]] * n

    return generate


def self_test(compiler, saltic_home=None):
    """Эталоны бенча и учебные программы — все зелёные; кривой код и неверный вывод — ни одного
    засчитанного."""
    ok, _ = run(references(), compiler, saltic_home=saltic_home)
    quiet = lambda _s: None  # noqa: E731 — 200 строк учебных программ в лог не нужны, нужен итог
    programs, _ = run(references(PROGRAMS), compiler, saltic_home=saltic_home, log=quiet, tasks=PROGRAMS)
    wrong = '```saltic\nuse io\n\nprogram() {\n    io.show("не то")\n    out none\n}\n```'
    broken = "```saltic\nuse io\nprogram() {\n    io.show(\n}\n```"
    bad, rows = run(
        lambda _p, _n: [wrong, broken], compiler, saltic_home=saltic_home, n=2, log=lambda _s: None
    )
    fails = []
    if ok["solved"] != ok["tasks"]:
        fails.append(f"эталоны: {ok['solved']}/{ok['tasks']}")
    if programs["solved"] != programs["tasks"]:
        fails.append(f"учебные программы: {programs['solved']}/{programs['tasks']}")
    if bad["solved"]:
        fails.append(f"неверные ответы засчитаны: {bad['solved']}")
    if any(r["compiled"] != 1 for r in rows):
        fails.append("кривой код собрался или верный не собрался")
    print(f"учебные программы: {programs['solved']}/{programs['tasks']} собрались и вывели ожидаемое")
    print("self-test:", "; ".join(fails) or "ok")
    return not fails


def openai_generator(url, model, temperature, max_tokens):
    """Модель через OpenAI-совместимый API: llama.cpp server, Ollama, vLLM."""

    def generate(task_prompt, n):
        answers = []
        for _ in range(n):
            body = {
                "model": model,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": task_prompt}],
            }
            req = urllib.request.Request(
                url.rstrip("/") + "/chat/completions",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=600) as resp:
                answers.append(json.load(resp)["choices"][0]["message"]["content"])
        return answers

    return generate


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--compiler", required=True, help="обёртка install_saltic.sh или bootstrap/saltic")
    ap.add_argument("--saltic-home", help="клон языка, если компилятор — его bootstrap/saltic")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--url")
    ap.add_argument("--model", default="saltic-coder")
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--rung", type=int)
    ap.add_argument("--report")
    a = ap.parse_args(argv)
    home = Path(a.saltic_home).resolve() if a.saltic_home else None
    if a.self_test:
        sys.exit(0 if self_test(a.compiler, home) else 1)
    if not a.url:
        ap.error("нужен --url или --self-test")
    gen = openai_generator(a.url, a.model, a.temperature, a.max_tokens)
    run(gen, a.compiler, saltic_home=home, n=a.n, k=a.k, rung=a.rung, report=a.report)


if __name__ == "__main__":
    main()
