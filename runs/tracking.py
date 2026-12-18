"""Трекинг прогонов в MLflow (ZEP-43): витрина всех прогонов поверх журнала CSV.

Один путь: runs.run открывает run MLflow на весь прогон (track), каждая строка
журнала (journal.append) уходит туда же метриками (row), файлы results/ и
чекпоинт — артефактами (artifact). Что пишется в run:

- теги: коммит (mlflow.source.git.commit = git hash, «+dirty» если правки), эксперимент;
- параметры: поля конфига, сиды, params.* (плоско);
- метрики: «<веха>/<метрика>» и «<веха>/passed», шаг = сид; «verdict/<веха>» в конце;
- артефакты: config.json, journal.csv (строки этого прогона), чекпоинт, results/*.

Хранилище локальное, без сервера: OUT/mlflow.db (SQLite) и OUT/mlartifacts/,
OUT = --out прогона (runs/out, на Kaggle /kaggle/working). Смотреть:
mlflow ui --backend-store-uri sqlite:///runs/out/mlflow.db
MAGGOT_MLFLOW=0 выключает трекинг (CSV пишется как раньше). Телеметрия MLflow
выключена в runs/__init__.py.
"""

import contextlib
import csv
import io
import math
import os
import re
from numbers import Number
from pathlib import Path

import mlflow
import numpy as np

from runs.config import seeds_of

SWITCH = "MAGGOT_MLFLOW"
_BAD = re.compile(r"[^\w\-. :/]")  # что MLflow не берёт в имени метрики/параметра
_rows = []  # строки журнала текущего прогона


def enabled():
    return os.environ.get(SWITCH, "1") != "0"


def uri(out):
    return f"sqlite:///{(Path(out).resolve() / 'mlflow.db').as_posix()}"


def key(*parts):
    return _BAD.sub("_", "/".join(str(p) for p in parts))


def flat(metrics, prefix=()):
    """Числа из вложенного словаря: {("a", "b"): 1.0}; строки и списки пропускаются."""
    out = {}
    for k, v in metrics.items():
        path = (*prefix, k)
        if isinstance(v, dict):
            out.update(flat(v, path))
        elif isinstance(v, Number | np.generic):
            x = float(v)
            if math.isfinite(x):
                out[path] = x
    return out


def params(cfg):
    p = {"name": cfg.name, "experiment": cfg.experiment, "sleep_dose": cfg.sleep_dose, "stage": cfg.stage}
    p["seeds"] = ",".join(str(s) for s in seeds_of(cfg))
    p.update({key("params", *k): v for k, v in flat(cfg.params).items()})
    p.update({key("params", k): str(v) for k, v in cfg.params.items() if not isinstance(v, Number | dict)})
    return p


@contextlib.contextmanager
def track(cfg, out):
    """Run MLflow на весь прогон; падение прогона закрывает run со статусом FAILED."""
    if not enabled():
        yield None
        return
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(uri(out))
    exp = mlflow.get_experiment_by_name(cfg.experiment)
    exp_id = (
        exp.experiment_id
        if exp
        else mlflow.create_experiment(cfg.experiment, artifact_location=(out / "mlartifacts").as_uri())
    )
    tags = {
        "mlflow.source.git.commit": cfg.git_hash,
        "experiment": cfg.experiment,
        "dirty": str(cfg.git_hash.endswith("+dirty")),
    }
    _rows.clear()
    with mlflow.start_run(experiment_id=exp_id, run_name=cfg.name, tags=tags) as r:
        mlflow.log_params(params(cfg))
        mlflow.log_dict(cfg.to_dict(), "config.json")
        try:
            yield r
        finally:
            _flush_journal()


def row(fields, metrics, passed):
    """Строка журнала (journal.append) → метрики активного run; без run — ничего."""
    if not enabled() or mlflow.active_run() is None:
        return
    _rows.append(fields)
    seed = fields["seed"]
    step = seed if isinstance(seed, int) else 0  # v4 пишет список сидов одной строкой
    m = {key(fields["milestone"], *k): v for k, v in flat(metrics).items()}
    if passed is not None:
        m[key(fields["milestone"], "passed")] = float(bool(passed))
    if m:
        mlflow.log_metrics(m, step=step)


def verdicts(vs):
    if mlflow.active_run() is not None and vs:
        mlflow.log_metrics({key("verdict", k): float(bool(v)) for k, v in vs.items()})
        mlflow.set_tag("passed", str(all(vs.values())))


def artifact(path, folder="results"):
    """Файл прогона (сводка, картинка УЗИ, чекпоинт) → артефакт активного run."""
    if enabled() and mlflow.active_run() is not None and Path(path).exists():
        mlflow.log_artifact(str(path), folder)


def _flush_journal():
    if not _rows:
        return
    buf = io.StringIO()
    w = csv.DictWriter(buf, list(_rows[0]))
    w.writeheader()
    w.writerows(_rows)
    mlflow.log_text(buf.getvalue(), "journal.csv")
    _rows.clear()
