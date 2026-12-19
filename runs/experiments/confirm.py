"""Эксперимент confirm: подтверждающий прогон гипотезы на запечатанных сидах (пререг §3, §5.3).

Сиды берутся только из prereg/sealed.py, в конфиге их нет (это проверяет test_prereg).
Прогон открывает их лишь с флагом --unseal и с чистого кода: git hash без «+dirty»
пишется в журнал (пререг §3.2). Один прогон на гипотезу (§3.5).

Гипотезы, для которых есть данные:
  H1 — эксперимент stage1 на 10 запечатанных сидах, успех = все 8 вех проходят;
  H2 — веха 1.5 (почкование, runs/experiments/budding.py), успех = все три критерия;
  H3 — 1.3 у родительской метакогниции с 3 каналами и с 1 (только волны) на тех же сидах;
       успех = разность точности выбора ≥ +5 п. п. и нижняя граница 95 % CI > 0;
  H3p — H3′: то же, но 1.3 трудная (шум кадров 0.2, без потолка) и свои сиды 3001–3010
       (prereg/DEVIATIONS.md, ZEP-82).
H4, H5 ждут своих модулей (слова) и здесь отказывают.
"""

import copy
from dataclasses import replace
from functools import partial

import numpy as np

from milestones.seeds import aggregate
from milestones.stage1 import m1_3_violation as m13
from prereg.sealed import CONFIRM_SEEDS, H3_PRIME_SEEDS
from runs import journal
from runs.brains import brain, grow
from runs.experiments import stage1
from runs.experiments.budding import budding
from worlds.prenatal import womb

H3_MIN_PP = 5.0  # пререг §5.3
H3_PRIME_NOISE = 0.2  # H3′: шум тестовых кадров 1.3 (prereg/DEVIATIONS.md)


class SealedError(RuntimeError):
    pass


def unseal(cfg, allowed, seeds=CONFIRM_SEEDS):
    """Открыть запечатанные сиды: только с --unseal и с чистого кода."""
    if not allowed:
        raise SealedError("подтверждающий прогон: запечатанные сиды открываются только с --unseal")
    if cfg.git_hash.endswith("+dirty"):
        raise SealedError("подтверждающий прогон только с закоммиченного кода (пререг §3.2)")
    return replace(cfg, seed=list(seeds), params={k: v for k, v in cfg.params.items() if k != "results"})


def bootstrap_ci(d, reps=2000, seed=0):
    """95 % percentile bootstrap интервал среднего."""
    rng = np.random.default_rng(seed)
    means = rng.choice(d, (reps, len(d))).mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _copy(parent, _seed=None):
    return copy.deepcopy(parent)


def h3(cfg, ck, log_path, noise=0.02, tag="H3"):
    diffs = []
    for channels in (womb.CHANNELS, ("waves",)):  # мозги сидов параллельно и в кэш (ZEP-80)
        grow(cfg.seed, channels)
    for seed in cfg.seed:
        acc, fresh = {}, False  # fresh: сид считали сейчас, а не взяли из чекпоинта (журнал без повторов)
        for name, channels in (("3", womb.CHANNELS), ("1", ("waves",))):
            unit = f"{seed}/{tag}/{name}"
            if not ck.done(unit):
                fresh = True
                parent = brain(seed, channels)
                ck.finish(unit, m13.check(partial(_copy, parent), seed, noise=noise))
            acc[name] = ck.result(unit).metrics["pair_acc_pp"]
        diffs.append(acc["3"] - acc["1"])
        if fresh:
            journal.append(
                log_path, cfg, seed, f"{tag} 1.3: 3 канала − 1", {"diff_pp": diffs[-1], **acc}, None
            )
    lo, hi = bootstrap_ci(np.array(diffs))
    ok = float(np.mean(diffs)) >= H3_MIN_PP and lo > 0
    journal.append(
        log_path, cfg, cfg.seed, tag, {"mean_diff_pp": float(np.mean(diffs)), "ci95": [lo, hi]}, ok
    )
    print(
        f"{tag}: разность {np.mean(diffs):+.1f} п. п., 95% CI [{lo:+.1f}, {hi:+.1f}] → {'успех' if ok else 'нет'}"
    )
    return {tag: ok}


def h3p(cfg, ck, log_path):
    """H3′: трудная 1.3 без потолка на своих запечатанных сидах (prereg/DEVIATIONS.md, ZEP-82)."""
    return h3(cfg, ck, log_path, noise=H3_PRIME_NOISE, tag="H3p")


def h2(cfg, ck, log_path):
    rs = []
    grow(cfg.seed)  # мозги сидов параллельно и в кэш (ZEP-80)
    for seed in cfg.seed:
        unit = f"{seed}/H2"
        fresh = not ck.done(unit)
        if fresh:
            ck.finish(unit, budding(brain(seed), seed))
        rs.append(ck.result(unit))
        if fresh:
            journal.append(log_path, cfg, seed, rs[-1].name, stage1.plain(rs[-1].metrics), rs[-1].passed)
    agg = aggregate(rs)
    journal.append(log_path, cfg, cfg.seed, "H2", stage1.plain(agg.metrics), agg.passed)
    print(f"H2: {agg} → {'успех' if agg.passed else 'нет'}")
    return {"H2": agg.passed}


HYPOTHESES = {"H1": stage1.run, "H2": h2, "H3": h3, "H3p": h3p}
SEEDS = {"H3p": H3_PRIME_SEEDS}  # у остальных гипотез — CONFIRM_SEEDS


def run(cfg, ck, log_path, allowed=False):
    hyp = cfg.params.get("hypothesis")
    if hyp not in HYPOTHESES:
        raise SealedError(f"гипотеза {hyp!r}: подтверждающий прогон есть только для {sorted(HYPOTHESES)}")
    return HYPOTHESES[hyp](unseal(cfg, allowed, SEEDS.get(hyp, CONFIRM_SEEDS)), ck, log_path)
