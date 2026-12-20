"""Вердикт по сидам и сводка через rliable (https://github.com/google-research/rliable).

Правило для всех вех: проходит среднее по сидам, а худший сид хуже порога
не больше чем на допуск. Сводка добавляет IQM и 95% bootstrap-интервал.
run() — веха на отложенных сидах HELDOUT_SEEDS одним вызовом.
"""

from dataclasses import dataclass, field

import numpy as np

try:  # rliable — в зависимостях (pyproject.toml); без него сводка просто без IQM
    from rliable import library as rly
    from rliable import metrics as rlm
except ImportError:
    rly = rlm = None

from milestones.thresholds import HELDOUT_SEEDS


@dataclass(frozen=True)
class Criterion:
    metric: str
    op: str  # ">=", ">", "<=", "<"
    threshold: float
    tol: float  # допуск худшего сида


@dataclass
class MilestoneResult:
    name: str
    passed: bool
    metrics: dict  # метрика -> значение (один сид) или список (по сидам)
    criteria: list = field(default_factory=list)
    details: dict = field(default_factory=dict)

    def __str__(self):
        mark = "PASS" if self.passed else "FAIL"
        nums = ", ".join(f"{k}={np.round(v, 3).tolist()}" for k, v in self.metrics.items())
        return f"[{mark}] {self.name}: {nums}"


def _holds(v, op, t):
    return {">=": v >= t, ">": v > t, "<=": v <= t, "<": v < t}[op]


def check_single(name, metrics, criteria, details=None):
    """Вердикт одного сида: все критерии выполняются."""
    ok = all(_holds(metrics[c.metric], c.op, c.threshold) for c in criteria)
    return MilestoneResult(name, bool(ok), dict(metrics), list(criteria), details or {})


def aggregate(results, require_mean_minus_std_positive=()):
    """Свести результаты одной вехи по сидам в общий вердикт.

    Для каждого критерия: среднее проходит порог, худший сид в пределах допуска.
    require_mean_minus_std_positive: метрики, для которых ещё нужно mean − σ > 0 (С1).
    """
    assert results and len({r.name for r in results}) == 1
    criteria = results[0].criteria
    per_seed = {k: np.array([r.metrics[k] for r in results], float) for k in results[0].metrics}
    ok, why = True, {}
    for c in criteria:
        v = per_seed[c.metric]
        mean_ok = _holds(v.mean(), c.op, c.threshold)
        worst = v.min() if c.op in (">=", ">") else v.max()
        relaxed = c.threshold - c.tol if c.op in (">=", ">") else c.threshold + c.tol
        worst_ok = _holds(worst, c.op, relaxed)
        why[c.metric] = {
            "mean": float(v.mean()),
            "worst": float(worst),
            "mean_ok": bool(mean_ok),
            "worst_ok": bool(worst_ok),
        }
        ok &= mean_ok and worst_ok
    for m in require_mean_minus_std_positive:
        v = per_seed[m]
        lo = float(v.mean() - v.std(ddof=1)) if len(v) > 1 else float(v.mean())
        why[m + ":mean-std"] = lo
        ok &= lo > 0
    return MilestoneResult(
        results[0].name,
        bool(ok),
        {k: v.tolist() for k, v in per_seed.items()},
        criteria,
        {"per_criterion": why, "summary": summarize(per_seed)},
    )


def run(check, seeds=HELDOUT_SEEDS, **kw):
    """Веха на отложенных сидах с общим вердиктом: run(m11.check, make_model=my_factory)."""
    return aggregate([check(seed=s, **kw) for s in seeds])


def summarize(per_seed, reps=2000):
    """Среднее, σ, IQM и 95% интервал по сидам; IQM и интервал считает rliable."""
    out = {}
    for k, vals in per_seed.items():
        v = np.asarray(vals, float)
        row = {
            "mean": float(v.mean()),
            "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "min": float(v.min()),
            "max": float(v.max()),
        }
        row.update(rliable_iqm(v, reps=reps))
        out[k] = row
    return out


def rliable_iqm(values, reps=2000):
    """IQM и stratified bootstrap 95% CI. Без rliable возвращает пустой словарь."""
    if rly is None:
        return {}
    scores = {"x": np.asarray(values, float).reshape(-1, 1)}  # [сиды, задачи]
    point, ci = rly.get_interval_estimates(scores, lambda s: np.array([rlm.aggregate_iqm(s)]), reps=reps)
    return {"iqm": float(point["x"][0]), "ci95": [float(ci["x"][0, 0]), float(ci["x"][1, 0])]}
