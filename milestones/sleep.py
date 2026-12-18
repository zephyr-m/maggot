"""Вехи сна С1–С4.

Протокол спящей модели (make_model(seed, ...) -> объект):
    train_day()             — дневное обучение;
    accuracy(split) -> п.п. — split: "heldout" (отложенные сцены) или "day" (дневные);
    pressure() -> float     — давление сна: накопленные флаги ошибок + удивление;
    sleep(dose)             — сон заданной дозы (1.0 = базовая), вход снаружи закрыт.

С1 прирост без новых данных: acc_heldout(после) − acc_heldout(до) ≥ 2 п. п.,
   и по сидам среднее − σ > 0.
С2 доза–ответ (0, ½, 1, 2): |доза 2 − доза 1| ≤ 1 п. п., доза 1 − доза 0 ≥ 2 п. п.
С3 давление после сна ≤ 20% от уровня перед сном.
С4 падение дневной точности сразу после пробуждения ≤ 2 п. п.
"""
from milestones import thresholds as T
from milestones.seeds import Criterion, aggregate, check_single

S1 = [Criterion("gain_pp", ">=", T.S1_GAIN_MIN_PP, T.WORST_SEED_TOL_PP)]
S2 = [Criterion("plateau_pp", "<=", T.S2_PLATEAU_MAX_PP, T.WORST_SEED_TOL_PP),
      Criterion("dose0_gap_pp", ">=", T.S2_DOSE0_GAP_MIN_PP, T.WORST_SEED_TOL_PP)]
S3 = [Criterion("pressure_after_pp", "<=", T.S3_PRESSURE_AFTER_MAX_PP, T.WORST_SEED_TOL_PP)]
S4 = [Criterion("wake_drop_pp", "<=", T.S4_DROP_MAX_PP, T.WORST_SEED_TOL_PP)]


def check_s1(acc_before, acc_after):
    return check_single("S1 gain without new data", {"gain_pp": acc_after - acc_before}, S1)


def check_s2(acc_by_dose):
    m = {"plateau_pp": abs(acc_by_dose[2.0] - acc_by_dose[1.0]),
         "dose0_gap_pp": acc_by_dose[1.0] - acc_by_dose[0.0]}
    return check_single("S2 dose-response", m, S2, {"acc_by_dose": dict(acc_by_dose)})


def check_s3(pressure_before, pressure_after):
    return check_single("S3 pressure released",
                        {"pressure_after_pp": 100 * pressure_after / pressure_before}, S3)


def check_s4(acc_day_before, acc_day_after_wake):
    return check_single("S4 no harm on waking", {"wake_drop_pp": acc_day_before - acc_day_after_wake}, S4)


def run_one_seed(make_model, seed, dose=1.0):
    """Прогон С1, С3, С4 при дозе dose и С2 по всем дозам на одном сиде."""
    m = make_model(seed)
    m.train_day()
    h0, d0, p0 = m.accuracy("heldout"), m.accuracy("day"), m.pressure()
    m.sleep(dose)
    h1, d1, p1 = m.accuracy("heldout"), m.accuracy("day"), m.pressure()
    by_dose = {}
    for d in T.S2_DOSES:
        md = make_model(seed)
        md.train_day()
        md.sleep(d)
        by_dose[d] = md.accuracy("heldout")
    return {"S1": check_s1(h0, h1), "S2": check_s2(by_dose),
            "S3": check_s3(p0, p1), "S4": check_s4(d0, d1)}


def run_suite(make_model, seeds=T.HELDOUT_SEEDS, dose=1.0):
    per = [run_one_seed(make_model, s, dose) for s in seeds]
    out = {}
    for k in ("S1", "S2", "S3", "S4"):
        extra = ("gain_pp",) if k == "S1" else ()
        out[k] = aggregate([p[k] for p in per], require_mean_minus_std_positive=extra)
    return out
