"""Прогон на Kaggle с видеокартой одной командой (ZEP-108): python tools/kaggle_run.py CONFIG [--ref REF].

Готовое: Kaggle Kernels (бесплатная GPU T4/P100, до 12 ч) и kaggle CLI (kaggle kernels push/status/
output). Ноутбук — kaggle/run_kaggle.py: клонирует репозиторий на ревизии REF и гоняет runs.run
по CONFIG; здесь в его копию вписываются REF и CONFIG, метаданные — с GPU. Скрипт ждёт конца и
скачивает вывод (журнал, чекпоинт, results/) в OUT. Ключ — из окружения: KAGGLE_API_TOKEN или
KAGGLE_USERNAME + KAGGLE_KEY (секреты репозитория; workflow .github/workflows/kaggle.yml).
"""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = "zephyrmuldash"  # владелец ноутбуков Kaggle (kaggle/kernel-metadata.json)
ACCELERATOR = "NvidiaTeslaT4"  # видеокарту просим явно: флаг enable_gpu новый CLI не смотрит
POLL = 60  # с между проверками статуса
DONE = ("complete", "error", "cancel")
DEPS = (
    "uv.lock",
    "worlds/room3d/body.py",
    "worlds/room3d/scans.py",
    "worlds/room3d/meadow.py",
)  # что входит в готовое


def slug(config):
    """Имя ноутбука по конфигу: runs/hands.json → maggot-hands."""
    return "maggot-" + re.sub(r"[^a-z0-9]+", "-", Path(config).stem.lower()).strip("-")


def deps_key():
    """Ключ готовых зависимостей: хеш uv.lock и списков моделей 3D-комнаты."""
    h = hashlib.sha256()
    for f in DEPS:
        h.update((ROOT / f).read_bytes())
    return h.hexdigest()[:12]


def deps_kernel(ref, work):
    """Папка ноутбука готовых зависимостей maggot-deps-<ключ> (kaggle/deps_kaggle.py, без GPU)."""
    work.mkdir(parents=True, exist_ok=True)
    key = deps_key()
    code = (ROOT / "kaggle" / "deps_kaggle.py").read_text(encoding="utf-8")
    code = code.replace('REF = "main"', f"REF = {ref!r}").replace('KEY = "dev"', f"KEY = {key!r}")
    (work / "deps_kaggle.py").write_text(code, encoding="utf-8")
    meta = json.loads((ROOT / "kaggle" / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta |= {"id": f"{USER}/maggot-deps-{key}", "title": f"maggot-deps-{key}", "code_file": "deps_kaggle.py"}
    (work / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta["id"]


def kernel(config, ref, work, deps=None):
    """Папка ноутбука: скрипт с вписанными REF и CONFIG и метаданные с GPU (и готовые зависимости deps)."""
    work.mkdir(parents=True, exist_ok=True)
    code = (ROOT / "kaggle" / "run_kaggle.py").read_text(encoding="utf-8")
    code = code.replace('os.environ.get("MAGGOT_REF", "main")', repr(ref))
    code = code.replace('os.environ.get("MAGGOT_CONFIG", "runs/stage1.json")', repr(config))
    code = code.replace('os.environ.get("MAGGOT_DEPS", "")', repr(deps.split("-")[-1] if deps else ""))
    (work / "run_kaggle.py").write_text(code, encoding="utf-8")
    meta = json.loads((ROOT / "kaggle" / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta |= {"id": f"{USER}/{slug(config)}", "title": slug(config), "enable_gpu": True}
    meta["kernel_sources"] = [deps] if deps else []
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
    end = time.time() + a.hours * 3600
    deps = _deps(a.ref, Path(a.out) / "deps", end)
    kid = kernel(a.config, a.ref, work, deps)
    _kaggle("kernels", "push", "-p", str(work), "--accelerator", ACCELERATOR)
    status = _wait(kid, end)
    _kaggle("kernels", "output", kid, "-p", str(out))
    if "complete" not in status:
        print(
            f"::error::Kaggle: {kid} оборвался ({status.strip() or 'время вышло'}), лог — в артефакте",
            flush=True,
        )
        sys.exit(1)
    _report(kid, out, a)


def _wait(kid, end, on_poll=None):
    """Ждать конца ноутбука kid (или срока end); статус в нижнем регистре.

    on_poll(статус, лог) — на каждом опросе (saltic_coder выкладывает ход прогона, ZEP-151)."""
    status = ""
    while time.time() < end:
        time.sleep(POLL)
        status = _kaggle("kernels", "status", kid).lower()
        log = subprocess.run(["kaggle", "kernels", "logs", kid], capture_output=True, text=True, check=False)
        print("  …", " | ".join(log.stdout.strip().splitlines()[-3:]), flush=True)  # ход прогона
        if on_poll:
            on_poll(status, log.stdout)
        if any(d in status for d in DONE):
            break
    return status


def _deps(ref, work, end):
    """Готовые зависимости: уже собранные с этим ключом — сразу, иначе собрать (CPU, раз на ключ).

    Не собрались — None: прогон поставит всё сам, как раньше.
    """
    shutil.rmtree(work, ignore_errors=True)
    did = deps_kernel(ref, work)
    have = subprocess.run(["kaggle", "kernels", "status", did], capture_output=True, text=True, check=False)
    if "complete" in have.stdout.lower():
        return did
    _kaggle("kernels", "push", "-p", str(work))
    if "complete" in _wait(did, end):
        return did
    log = subprocess.run(["kaggle", "kernels", "logs", did], capture_output=True, text=True, check=False)
    tail = "\n".join(log.stdout.strip().splitlines()[-15:])
    _note("warning", f"готовые зависимости {did} не собрались: прогон ставит всё сам; хвост лога:\n{tail}")
    return None


def _find(out, name):
    """Файл вывода ноутбука (kaggle кладёт его в out или глубже); текст или «?»."""
    hits = sorted(out.rglob(name))
    return hits[0].read_text(encoding="utf-8").strip() if hits else "?"


def _note(kind, text):
    """Аннотация GitHub (видна в проверке PR без логов); переводы строк — %0A."""
    print(f"::{kind}::" + text.replace("%", "%25").replace("\n", "%0A"), flush=True)


def _report(kid, out, a):
    """Итог в проверку PR: кто рисовал, вердикт, сводки results/, файлы и хвост лога Kaggle."""
    code, gl = _find(out, "returncode.txt"), _find(out, "renderer.txt")
    files = [
        str(f.relative_to(out))
        for f in sorted(out.rglob("*"))
        if f.is_file() and not {"kernel", "deps"} & set(f.parts)
    ]
    log = subprocess.run(["kaggle", "kernels", "logs", kid], capture_output=True, text=True, check=False)
    _note("notice", f"Kaggle {a.config} на {a.ref}: глаза рисует {gl}; файлы: {', '.join(files) or 'нет'}")
    for f in sorted(out.rglob("*.json")):
        if "kernel" not in f.parts and "deps" not in f.parts:
            _note("notice", f"{f.name}: {f.read_text(encoding='utf-8')[:1500]}")
    tail = "\n".join(log.stdout.strip().splitlines()[-15:])
    if code == "gpu":
        _note("error", f"Kaggle без видеокарты: глаза рисует {gl}; прогон не запускался")
        sys.exit(1)
    if code != "0":  # красная проверка — и сбой, и FAIL вехи: PR и агент узнают сразу (ZEP-121)
        what = "сбой прогона" if "Traceback" in tail else "вехи не пройдены"
        _note("error", f"{what} (код {code}); хвост лога Kaggle:\n{tail}")
        sys.exit(1)
    _note("notice", "вехи пройдены")


if __name__ == "__main__":
    main()
