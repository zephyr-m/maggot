"""Веха 2.3 Зрение дозревает (питч «первые месяцы», шаг 1, Г1, Г5): узнаёт предмет где угодно.

Зонд — 22 понятия: линейный классификатор (логистическая регрессия) учится на видимых кадрах
сцен с одним предметом одного дня и проверяется на отложенном дне. Признаки — зрение Опарыша
(heads/vision.py), глаза эталона (parent.space) и пиксели.
  eyes_margin_pp   = точность зрения − глаз эталона, п. п.                   ≥ 5
  pixels_margin_pp = точность зрения − пикселей, п. п.                       ≥ 5
  yoked_loss_pp    = точность (зрение на дне спаренного мобиля − своего)     ≤ 2
Прогон — runs/experiments/vision.py.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from milestones import thresholds as T
from milestones.seeds import Criterion, check_single

NAME = "2.3 vision"
CRITERIA = [
    Criterion("eyes_margin_pp", ">=", T.VISION_EYES_MARGIN_MIN_PP, T.WORST_SEED_TOL_PP),
    Criterion("pixels_margin_pp", ">=", T.VISION_PIXELS_MARGIN_MIN_PP, T.WORST_SEED_TOL_PP),
    Criterion("yoked_loss_pp", "<=", T.VISION_YOKED_LOSS_MAX_PP, T.WORST_SEED_TOL_PP),
]


def probe(train, y, test, y_test):
    """Точность (%) линейного зонда понятий: train/test — признаки кадров, y — понятия."""
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(train, y)
    return float(clf.score(test, y_test) * 100)


def check(acc):
    """acc: точность зонда, % — {"vision", "eyes", "pixels", "vision_yoked"}."""
    m = {
        "eyes_margin_pp": acc["vision"] - acc["eyes"],
        "pixels_margin_pp": acc["vision"] - acc["pixels"],
        "yoked_loss_pp": acc["vision_yoked"] - acc["vision"],
    }
    return check_single(NAME, m, CRITERIA, {"acc_pp": dict(acc)})
