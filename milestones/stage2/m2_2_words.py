"""Веха 2.2 Первые слова = H4 (питч рождения, шаг 6, Г5, ZEP-78): слово мамы называет предмет.

Слово — ещё одна грань в связке сознания (heads.binding.Words, решение Zephyr 19.12): фраза мамы
связывается с тем, что Опарыш видит в этот миг, контрастно, как CVCL (Vong et al. 2024). Зонд — выбор
референта из WORDS_CHOICES сцен, которых он не видел: одна с предметом слова, остальные — с другими
понятиями; WORDS_TRIALS проб на слово. Контроль — та же голова на перемешанных парах слово–сцена.
  acc_pp       = средняя точность выбора, %                        ≥ 61,6 (CVCL)
  above_chance = слов выше шанса (биномиальный тест, Холм, p < 0,05)  ≥ 15 из 22
  control_pp   = точность на перемешанных парах, %                  ≤ 30 (иначе прогон не засчитан)
Прогон — runs/experiments/words.py. Пороги — пререг H4 как есть.
"""

import numpy as np
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests

from milestones import thresholds as T
from milestones.seeds import Criterion, check_single

NAME = "2.2 words"
CRITERIA = [
    Criterion("acc_pp", ">=", T.WORDS_ACC_MIN_PP, T.WORST_SEED_TOL_PP),
    Criterion("above_chance", ">=", T.WORDS_ABOVE_CHANCE_MIN, 0),
    Criterion("control_pp", "<=", T.WORDS_CONTROL_MAX_PP, T.WORST_SEED_TOL_PP),
]


def trials(choose, pool, words, rng, n=T.WORDS_TRIALS, k=T.WORDS_CHOICES):
    """Выбор из k сцен: pool — {понятие: признаки невиданных сцен (m, d)}; {слово: [верно?]}."""
    out = {}
    for w in words:
        others = [c for c in pool if c != w]
        hits = []
        for _ in range(n):
            names = [w, *rng.choice(others, k - 1, replace=False)]
            scenes = [pool[c][rng.integers(len(pool[c]))] for c in names]
            order = rng.permutation(k)
            hits.append(int(order[choose(w, [scenes[i] for i in order])]) == 0)
        out[w] = hits
    return out


def above_chance(per_word, k=T.WORDS_CHOICES, alpha=T.WORDS_ALPHA):
    """Сколько слов выше шанса 1/k: биномиальный тест (больше), поправка Холма."""
    p = [binomtest(sum(h), len(h), 1 / k, alternative="greater").pvalue for h in per_word.values()]
    return int(multipletests(p, alpha, method="holm")[0].sum())


def check(per_word, control):
    """per_word, control — {слово: [верно?]} у головы на настоящих и на перемешанных парах."""
    acc = {w: float(np.mean(h) * 100) for w, h in per_word.items()}
    m = {
        "acc_pp": float(np.mean(list(acc.values()))),
        "above_chance": above_chance(per_word),
        "control_pp": float(np.mean([np.mean(h) for h in control.values()]) * 100),
    }
    return check_single(NAME, m, CRITERIA, {"acc_pp": acc})
