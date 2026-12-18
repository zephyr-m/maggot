"""Веха 1.0 Места под головы (ZEP-63): на 4 нед три места есть, молчат и основу не меняют.

Опора: нервная трубка на 4 нед даёт три первичных мозговых пузыря, функции у них ещё нет
(spec/mental_age.md). Один прогон такта на тех же клипах — с местами и без них:
  places_max_abs   = max |выход мест 2 и 3|                          ≤ 0
  parent_drift     = 1, если веса родительской метакогниции разошлись ≤ 0
  meta_shift       = max |p метакогниции с местами − без них|        ≤ 0
Соперник: места — копии метакогниции (говорят сразу, без почкования).
"""

import numpy as np

from milestones import thresholds as T
from milestones.seeds import Criterion, check_single

NAME = "1.0 nest"
CRITERIA = [
    Criterion("places_max_abs", "<=", T.NEST_SILENT_MAX, 0.0),
    Criterion("parent_drift", "<=", T.NEST_PARENT_DRIFT_MAX, 0.0),
    Criterion("meta_shift", "<=", T.NEST_META_SHIFT_MAX, 0.0),
]


def check(places, fp_with, fp_without, p_with, p_without, week):
    """places: выходы мест 2 и 3 по тактам; fp_*: отпечатки весов после жизни с местами и без;
    p_*: p метакогниции по тактам; week: неделя срока, на которой проверяем."""
    places, p_with, p_without = (np.asarray(a, float) for a in (places, p_with, p_without))
    m = {
        "places_max_abs": float(np.abs(places).max()),
        "parent_drift": int(fp_with != fp_without),
        "meta_shift": float(np.abs(p_with - p_without).max()),
    }
    return check_single(NAME, m, CRITERIA, {"week": week})
