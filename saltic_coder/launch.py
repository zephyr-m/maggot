"""Дообучение saltic_coder на Kaggle одной командой (ZEP-151): python -m saltic_coder.launch [--ref REF].

То же, что tools/kaggle_run.py для прогонов мозга (push, ожидание, вывод, аннотации) — его
функции и берём. Ноутбук — saltic_coder/kaggle_train.py с вписанными REF и аргументами
обучения, метаданные — с GPU и интернетом. Ключ — KAGGLE_API_TOKEN или KAGGLE_USERNAME +
KAGGLE_KEY (секреты репозитория; workflow .github/workflows/saltic-coder.yml).

--from-version N (ZEP-152) — доучивание: адаптер из вывода версии N уходит набором данных
Kaggle DATASET и подключается к ноутбуку; данные — учебные программы и выборка из репозиториев,
бенч «до» пропускается.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import kaggle_run  # noqa: E402

SLUG = "saltic-coder"
EVERY = 600  # с между обновлениями хода прогона на GitHub
TAIL = 40  # строк лога Kaggle в обновлении
DATASET = f"{kaggle_run.USER}/{SLUG}-lora"  # адаптер для доучивания (ZEP-152)
# доучивание: программы трижды + 400 примеров из репозиториев, чтобы не забыть остальное
CONTINUE_COLLECT = "--sample 400 --programs-repeat 3"
CONTINUE_TRAIN = "--skip-bench-before --lr 1e-4"


CARET = re.compile(r"\^([@-_])")  # байты 0x80–0x9F Kaggle печатает «шапкой»: 0x88 → «^H»


def unmangle(text):
    """Поток `kaggle kernels logs --follow` читает UTF-8 как latin-1 («шаг» → «Ñ^HÐ°Ð³»), а управляющие
    байты 0x80–0x9F печатает как ^X. Возвращаем байты как были и читаем UTF-8 построчно;
    строка не разобралась — оставляем как есть."""
    fixed = []
    for line in text.split("\n"):
        raw = (
            CARET.sub(lambda m: chr(0x40 + ord(m.group(1))), line)
            if "Ð" in line or "Ñ" in line or "â" in line
            else line
        )
        try:
            fixed.append(raw.encode("latin-1").decode("utf-8"))
        except (UnicodeEncodeError, UnicodeDecodeError):
            fixed.append(line)
    return "\n".join(fixed)


class Progress:
    """Ход прогона в задаче GitHub (ZEP-151): журнал шага Actions виден только после конца шага,
    а задачу читают когда угодно. Одна задача на прогон, один комментарий, правится раз в EVERY с.
    Нет GITHUB_TOKEN (запуск с машины) — молчит. Сбой GitHub прогон не роняет."""

    def __init__(self, title, env=os.environ):
        self.token, self.repo = env.get("GITHUB_TOKEN"), env.get("GITHUB_REPOSITORY")
        self.issue = self.comment = None
        self.last = 0.0
        if self.token and self.repo:
            run = (
                f"{env.get('GITHUB_SERVER_URL', '')}/{self.repo}/actions/runs/{env.get('GITHUB_RUN_ID', '')}"
            )
            made = self._api("POST", "issues", {"title": title, "body": f"Прогон: {run}", "labels": [SLUG]})
            self.issue = made and made["number"]

    def _api(self, method, path, body):
        req = urllib.request.Request(
            f"https://api.github.com/repos/{self.repo}/{path}",
            data=json.dumps(body).encode(),
            method=method,
            headers={"Authorization": f"Bearer {self.token}", "Accept": "application/vnd.github+json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.load(resp)
        except (urllib.error.URLError, OSError, ValueError) as e:
            print(f"::warning::ход прогона на GitHub не записан: {e}", flush=True)
            return None

    def follow(self, kid, path):
        """Живой лог: разовый `kaggle kernels logs` отдаёт лог только после конца прогона,
        поток идёт через --follow — пишем его в файл и берём хвост оттуда. Поток закрылся
        (ноутбук ещё в очереди, обрыв) — на следующем опросе открываем заново: сервер
        отдаёт лог с начала, поэтому файл пишется заново, а не дописывается."""
        self.kid, self.live = kid, path
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as sink:
            self.proc = subprocess.Popen(
                ["kaggle", "kernels", "logs", kid, "--follow"], stdout=sink, stderr=sink
            )
        return self.proc

    def stop(self):
        if getattr(self, "proc", None) and self.proc.poll() is None:
            self.proc.terminate()

    def __call__(self, status, log, force=False):
        if (
            getattr(self, "proc", None)
            and self.proc.poll() is not None
            and not any(d in status for d in kaggle_run.DONE)
        ):
            self.follow(self.kid, self.live)
        if not self.issue or (not force and time.time() - self.last < EVERY):
            return
        self.last = time.time()
        live = getattr(self, "live", None)
        if live and live.exists() and live.stat().st_size and not log.strip():
            log = unmangle(live.read_text(encoding="utf-8", errors="replace"))
        tail = "\n".join(log.strip().splitlines()[-TAIL:])[-60000:]
        body = {
            "body": f"**{status.strip() or '…'}** · {time.strftime('%H:%M UTC', time.gmtime())}\n\n```\n{tail}\n```"
        }
        if self.comment:
            self._api("PATCH", f"issues/comments/{self.comment}", body)
        else:
            made = self._api("POST", f"issues/{self.issue}/comments", body)
            self.comment = made and made["id"]

    def close(self, ok):
        if self.issue:
            reason = "completed" if ok else "not_planned"
            self._api("PATCH", f"issues/{self.issue}", {"state": "closed", "state_reason": reason})


def kernel(ref, work, train_args="", collect_args="", lora=None):
    """Папка ноутбука: kaggle_train.py с вписанными REF и аргументами, метаданные с GPU.
    lora — набор данных Kaggle с адаптером для доучивания."""
    work.mkdir(parents=True, exist_ok=True)
    code = (ROOT / "saltic_coder" / "kaggle_train.py").read_text(encoding="utf-8")
    code = code.replace('os.environ.get("SALTIC_CODER_REF", "main")', repr(ref))
    code = code.replace('os.environ.get("SALTIC_CODER_ARGS", "")', repr(train_args))
    code = code.replace('os.environ.get("SALTIC_CODER_COLLECT", "")', repr(collect_args))
    code = code.replace('os.environ.get("SALTIC_CODER_LORA", "")', repr(lora or ""))
    (work / "kaggle_train.py").write_text(code, encoding="utf-8")
    meta = json.loads((ROOT / "kaggle" / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta |= {
        "id": f"{kaggle_run.USER}/{SLUG}",
        "title": SLUG,
        "code_file": "kaggle_train.py",
        "enable_gpu": True,
        "enable_internet": True,
        "kernel_sources": [],
        "dataset_sources": [lora] if lora else [],
    }
    (work / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta["id"]


def upload_lora(version, work):
    """Адаптер из вывода версии N → набор данных DATASET (новый или его новая версия). Качаем
    только lora/: в выводе бывают гигабайты GGUF, раннеру GitHub они ни к чему."""
    got = work / "output"
    kid = f"{kaggle_run.USER}/{SLUG}/{version}"
    kaggle_run._kaggle("kernels", "output", kid, "-p", str(got), "--file-pattern", "lora/")
    configs = sorted(got.rglob("adapter_config.json"))
    if not configs:
        kaggle_run._note("error", f"в выводе {kid} нет адаптера (lora/adapter_config.json)")
        sys.exit(1)
    data = work / "dataset"
    shutil.copytree(configs[0].parent, data)
    meta = {"title": f"{SLUG} lora", "id": DATASET, "licenses": [{"name": "CC0-1.0"}]}
    (data / "dataset-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    size = sum(f.stat().st_size for f in data.iterdir()) / 2**20
    print(f"адаптер версии {version}: {size:.0f} МБ → набор данных {DATASET}", flush=True)
    made = subprocess.run(
        ["kaggle", "datasets", "create", "-p", str(data), "-q"], capture_output=True, text=True, check=False
    )
    if made.returncode:  # набор уже есть — новая версия
        print(made.stdout.strip(), made.stderr.strip(), flush=True)
        kaggle_run._kaggle("datasets", "version", "-p", str(data), "-m", f"адаптер версии {version}", "-q")
    # пока Kaggle разбирает загрузку, ноутбук набор не видит
    end = time.time() + 1800
    while time.time() < end:
        status = subprocess.run(
            ["kaggle", "datasets", "status", DATASET], capture_output=True, text=True, check=False
        )
        print(f"набор данных: {status.stdout.strip()}", flush=True)
        if "ready" in status.stdout:
            return DATASET
        time.sleep(30)
    kaggle_run._note("error", f"набор данных {DATASET} не готов за 30 мин")
    sys.exit(1)


def summary(out):
    """Сводки бенча до и после из вывода ноутбука: {"before": {...}, "after": {...}}."""
    found = {}
    for name in ("before", "after"):
        hits = sorted(out.rglob(f"bench_{name}.json"))
        if hits:
            found[name] = json.loads(hits[0].read_text(encoding="utf-8"))["summary"]
    return found


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="main")
    ap.add_argument("--train-args", default="", help="доп. аргументы saltic_coder.train, например --epochs 2")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "out" / SLUG)
    ap.add_argument("--hours", type=float, default=5.5, help="сколько ждать (лимит job GitHub — 6 ч)")
    ap.add_argument(
        "--attach",
        metavar="ВЕРСИЯ",
        help="не пушить новую версию, а следить за идущей версией N (лог, итог, бенч)",
    )
    ap.add_argument(
        "--from-version",
        metavar="ВЕРСИЯ",
        help="доучить адаптер из вывода версии N на учебных программах (ZEP-152)",
    )
    a = ap.parse_args(argv)
    when = time.strftime("%d.%m %H:%M UTC", time.gmtime())
    if a.attach:
        kid = (
            f"{kaggle_run.USER}/{SLUG}/{a.attach}"  # без версии Kaggle берёт последнюю — она может быть не та
        )
        progress = Progress(f"saltic-coder: слежу за версией {a.attach} на Kaggle, {when}")
    else:
        work = a.out / "kernel"
        shutil.rmtree(work, ignore_errors=True)
        lora, collect_args, train_args = None, "", a.train_args
        if a.from_version:
            lora = upload_lora(a.from_version, a.out / "lora-upload")
            collect_args, train_args = CONTINUE_COLLECT, f"{CONTINUE_TRAIN} {a.train_args}".strip()
        kid = kernel(a.ref, work, train_args, collect_args, lora)
        what = f"доучивание версии {a.from_version}" if a.from_version else "обучение"
        progress = Progress(f"saltic-coder: {what} на Kaggle, {a.ref}, {when}")
        kaggle_run._kaggle("kernels", "push", "-p", str(work), "--accelerator", kaggle_run.ACCELERATOR)
    progress.follow(kid, a.out / "kaggle-live.log")
    status = kaggle_run._wait(kid, time.time() + a.hours * 3600, on_poll=progress)
    progress.stop()
    kaggle_run._kaggle("kernels", "output", kid, "-p", str(a.out))
    # лог ноутбука — в артефакт целиком, хвост — в аннотацию: ошибку видно без захода на Kaggle
    log = subprocess.run(["kaggle", "kernels", "logs", kid], capture_output=True, text=True, check=False)
    (a.out / "kaggle.log").write_text(log.stdout, encoding="utf-8")
    progress(status, log.stdout, force=True)
    seen = summary(a.out)
    for name, s in seen.items():
        kaggle_run._note("notice", f"бенч {name}: {json.dumps(s, ensure_ascii=False)}")
    # только сборка GGUF (--export-only): бенча нет, итог — сам файл
    built = "--export-only" in a.train_args and any(a.out.rglob("*.gguf"))
    if "complete" not in status or ("after" not in seen and not built):
        tail = "\n".join(log.stdout.strip().splitlines()[-40:])
        why = status.strip() or "время вышло"
        kaggle_run._note(
            "error", f"Kaggle: {kid} не дошёл до бенча после обучения ({why}); хвост лога:\n{tail}"
        )
        progress.close(ok=False)
        sys.exit(1)
    progress.close(ok=True)


if __name__ == "__main__":
    main()
