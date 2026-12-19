"""Прогон на Kaggle с видеокартой одной командой (ZEP-108): python tools/kaggle_run.py CONFIG [--ref REF].

Готовое: Kaggle Kernels (бесплатная GPU T4/P100, до 12 ч) и kaggle CLI (kaggle kernels push/status/
output). Ноутбук — kaggle/run_kaggle.py: клонирует репозиторий на ревизии REF и гоняет runs.run
по CONFIG; здесь в его копию вписываются REF и CONFIG, метаданные — с GPU. Скрипт ждёт конца и
скачивает вывод (журнал, чекпоинт, results/) в OUT. Ключ — из окружения: KAGGLE_API_TOKEN или
KAGGLE_USERNAME + KAGGLE_KEY (секреты репозитория; workflow .github/workflows/kaggle.yml).
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = "zephyrmuldash"  # владелец ноутбуков Kaggle (kaggle/kernel-metadata.json)
POLL = 60  # с между проверками статуса
DONE = ("complete", "error", "cancel")


def slug(config):
    """Имя ноутбука по конфигу: runs/hands.json → maggot-hands."""
    return "maggot-" + re.sub(r"[^a-z0-9]+", "-", Path(config).stem.lower()).strip("-")


def kernel(config, ref, work):
    """Папка ноутбука: скрипт с вписанными REF и CONFIG и метаданные с GPU."""
    work.mkdir(parents=True, exist_ok=True)
    code = (ROOT / "kaggle" / "run_kaggle.py").read_text(encoding="utf-8")
    code = code.replace('os.environ.get("MAGGOT_REF", "main")', repr(ref))
    code = code.replace('os.environ.get("MAGGOT_CONFIG", "runs/stage1.json")', repr(config))
    (work / "run_kaggle.py").write_text(code, encoding="utf-8")
    meta = json.loads((ROOT / "kaggle" / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta |= {"id": f"{USER}/{slug(config)}", "title": slug(config), "enable_gpu": True}
    (work / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta["id"]


def _kaggle(*args):
    out = subprocess.run(["kaggle", *args], capture_output=True, text=True, check=False)
    print(out.stdout.strip(), out.stderr.strip(), flush=True)
    if out.returncode:  # ::error:: — аннотация GitHub: видна в проверке PR без логов
        detail = (out.stderr or out.stdout).strip().replace("\n", " ")[:500]
        print(f"::error::kaggle {args[0]} {args[1]}: код {out.returncode}: {detail}", flush=True)
        sys.exit(1)
    return out.stdout


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--ref", default="main")
    ap.add_argument("--out", default=str(ROOT / "runs" / "out" / "kaggle"))
    ap.add_argument("--hours", type=float, default=5.5, help="сколько ждать (лимит job GitHub — 6 ч)")
    a = ap.parse_args(argv)
    work, out = Path(a.out) / "kernel", Path(a.out)
    shutil.rmtree(work, ignore_errors=True)
    kid = kernel(a.config, a.ref, work)
    _kaggle("kernels", "push", "-p", str(work))
    end, status = time.time() + a.hours * 3600, ""
    while time.time() < end:
        time.sleep(POLL)
        status = _kaggle("kernels", "status", kid).lower()
        log = subprocess.run(["kaggle", "kernels", "logs", kid], capture_output=True, text=True, check=False)
        print("  …", " | ".join(log.stdout.strip().splitlines()[-3:]), flush=True)  # ход прогона
        if any(d in status for d in DONE):
            break
    _kaggle("kernels", "output", kid, "-p", str(out))
    if "complete" not in status:
        print(
            f"::error::Kaggle: {kid} оборвался ({status.strip() or 'время вышло'}), лог — в артефакте",
            flush=True,
        )
        sys.exit(1)
    code = (out / "returncode.txt").read_text().strip() if (out / "returncode.txt").exists() else "?"
    gl = (out / "renderer.txt").read_text().strip() if (out / "renderer.txt").exists() else "?"
    if code == "gpu":
        print(f"::error::Kaggle без видеокарты: глаза рисует {gl}; прогон не запускался", flush=True)
        sys.exit(1)
    print(f"::notice::Kaggle: глаза рисует {gl}", flush=True)
    verdict = "пройдены" if code == "0" else "не пройдены или сбой (лог — в артефакте)"
    print(f"::notice::Kaggle {a.config} на {a.ref}: вехи {verdict}", flush=True)


if __name__ == "__main__":
    main()
