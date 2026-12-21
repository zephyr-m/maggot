"""Дообучение saltic_coder на Kaggle одной командой (ZEP-151): python -m saltic_coder.launch [--ref REF].

То же, что tools/kaggle_run.py для прогонов мозга (push, ожидание, вывод, аннотации) — его
функции и берём. Ноутбук — saltic_coder/kaggle_train.py с вписанными REF и аргументами
обучения, метаданные — с GPU и интернетом. Ключ — KAGGLE_API_TOKEN или KAGGLE_USERNAME +
KAGGLE_KEY (секреты репозитория; workflow .github/workflows/saltic-coder.yml).
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import kaggle_run  # noqa: E402

SLUG = "saltic-coder"


def kernel(ref, work, train_args=""):
    """Папка ноутбука: kaggle_train.py с вписанными REF и аргументами, метаданные с GPU."""
    work.mkdir(parents=True, exist_ok=True)
    code = (ROOT / "saltic_coder" / "kaggle_train.py").read_text(encoding="utf-8")
    code = code.replace('os.environ.get("SALTIC_CODER_REF", "main")', repr(ref))
    code = code.replace('os.environ.get("SALTIC_CODER_ARGS", "")', repr(train_args))
    (work / "kaggle_train.py").write_text(code, encoding="utf-8")
    meta = json.loads((ROOT / "kaggle" / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta |= {
        "id": f"{kaggle_run.USER}/{SLUG}",
        "title": SLUG,
        "code_file": "kaggle_train.py",
        "enable_gpu": True,
        "enable_internet": True,
        "kernel_sources": [],
    }
    (work / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta["id"]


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
    a = ap.parse_args(argv)
    work = a.out / "kernel"
    shutil.rmtree(work, ignore_errors=True)
    kid = kernel(a.ref, work, a.train_args)
    kaggle_run._kaggle("kernels", "push", "-p", str(work), "--accelerator", kaggle_run.ACCELERATOR)
    status = kaggle_run._wait(kid, time.time() + a.hours * 3600)
    kaggle_run._kaggle("kernels", "output", kid, "-p", str(a.out))
    # лог ноутбука — в артефакт целиком, хвост — в аннотацию: ошибку видно без захода на Kaggle
    log = subprocess.run(["kaggle", "kernels", "logs", kid], capture_output=True, text=True, check=False)
    (a.out / "kaggle.log").write_text(log.stdout, encoding="utf-8")
    seen = summary(a.out)
    for name, s in seen.items():
        kaggle_run._note("notice", f"бенч {name}: {json.dumps(s, ensure_ascii=False)}")
    if "complete" not in status or "after" not in seen:
        tail = "\n".join(log.stdout.strip().splitlines()[-40:])
        why = status.strip() or "время вышло"
        kaggle_run._note(
            "error", f"Kaggle: {kid} не дошёл до бенча после обучения ({why}); хвост лога:\n{tail}"
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
