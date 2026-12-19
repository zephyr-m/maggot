"""Веха 2.1 Связка граней (ZEP-22, питч рождения, шаг 5): звук, картинка и форма — одно событие.

Голова связки (heads/binding.py) учится ждать звук по смене картинки и по смене формы.
Зонд на отложенных сценах: та же сцена, звук в такт против сдвинутого во времени, AUC по
согласию грани со звуком. Картинку и форму вместе не учили — их связывает звук (перенос).
  min_sync_auc      = min AUC картинка↔звук, форма↔звук                     ≥ 0,8
  transfer_auc      = AUC картинка↔форма через звук                          ≥ 0,7
  min_untrained_gap = min по трём парам (AUC обученной − AUC необученной)    ≥ 0,2
Соперник: голова со случайными весами того же масштаба (без обучения).
Прогон — runs/experiments/binding.py.
"""

from milestones import thresholds as T
from milestones.seeds import Criterion, check_single

NAME = "2.1 binding"
PAIRS = ("picture", "shape", "transfer")
CRITERIA = [
    Criterion("min_sync_auc", ">=", T.BIND_SYNC_AUC_MIN, T.WORST_SEED_TOL_FRAC),
    Criterion("transfer_auc", ">=", T.BIND_TRANSFER_AUC_MIN, T.WORST_SEED_TOL_FRAC),
    Criterion("min_untrained_gap", ">=", T.BIND_UNTRAINED_MARGIN_MIN, T.WORST_SEED_TOL_FRAC),
]


def check(trained, untrained):
    """trained / untrained: {пара: AUC «в такт против сдвинутого»} для пар PAIRS."""
    m = {
        "min_sync_auc": min(trained["picture"], trained["shape"]),
        "transfer_auc": trained["transfer"],
        "min_untrained_gap": min(trained[k] - untrained[k] for k in PAIRS),
    }
    return check_single(NAME, m, CRITERIA, {"trained": dict(trained), "untrained": dict(untrained)})
