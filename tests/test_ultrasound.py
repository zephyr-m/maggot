"""УЗИ утробы (ZEP-26, ZEP-45): срезы по неделям срока только читают родительскую метакогницию и видят рост
(и спинной мозг глазами родительской метакогниции, ZEP-44).

Быстрые: доза по неделям, срез не меняет веса, зонд работает, рост ожидания и удивления
на малой утробе одного сида. Медленный: те же выводы на 3 отложенных сидах и полной утробе,
и правило физики по удивлению растёт к рождению (ZEP-32).
"""

import copy
import itertools

import numpy as np
import pytest

from milestones.thresholds import HELDOUT_SEEDS
from parent import Parent
from parent.gestation import BIRTH, CALENDAR, born, dose, gestate, womb_of
from ultrasound import scan
from ultrasound.probes import probe_sets, ridge_probe, surprise
from ultrasound.scan import fingerprint, scan_sets

SEED = HELDOUT_SEEDS[0]


def small_womb(seed):
    return womb_of(seed, n_env=40, n_events=60, n_drift=30, n_waves=30)


def test_dose_grows_with_weeks_to_full_womb():
    d = [dose(w) for w in CALENDAR]
    assert d[0] == (0, 0) and CALENDAR[0] == 0 and CALENDAR[-1] == BIRTH
    assert d[-1] == (30, 60)
    assert all(a <= b for a, b in itertools.pairwise(d))


def test_week0_is_conception_untrained_parent():
    ((w, t),) = gestate(SEED, small_womb(SEED), weeks=(0,))
    assert w == 0 and fingerprint(t) == fingerprint(Parent(SEED))


def test_ridge_probe_reads_linear_signal_and_not_noise():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(4), 50)
    X = rng.normal(size=(200, 20))
    assert ridge_probe(X, y, 4) < 0.45  # шум ≈ шанс 0,25
    X[np.arange(200), y] += 3  # у каждого класса своя ось
    assert ridge_probe(X, y, 4) > 0.9


def test_physics_probe_shows_whole_event_and_reads_surprise():
    """ZEP-32: клип «физики» целиком, как в 1.2 (толчок шара-зонда в конце), признак — удивление."""
    clips, y, k, kind = probe_sets(SEED, n_per_class=2)["физика"]
    assert kind == "surprise" and k == 4 and sorted(set(y)) == [0, 1, 2, 3]
    assert {len(c) for c in clips} == {50}
    t = Parent(SEED)
    fp = fingerprint(t)
    s = surprise(t, clips[0])
    assert s.shape == (50,) and np.array_equal(s, t.errors(clips[0]))
    assert fingerprint(t) == fp


def test_scan_is_read_only_and_sees_growth():
    sets = scan_sets(SEED, n_per_class=12, n_heldout=10, n_voe=14)
    scans = {}
    for w, t in gestate(SEED, small_womb(SEED), weeks=(0, BIRTH)):
        before = copy.deepcopy(t)
        fp = fingerprint(t)
        scans[w] = scan(t, sets)
        assert fingerprint(t) == fp, "УЗИ поменяло веса родительской метакогниции"
        assert len(t.fast.K) == len(before.fast.K) == 0
        assert set(scans[w]["probes"]) == {"что", "физика", "предвидение"}
        assert all(0 <= v <= 1 for v in scans[w]["probes"].values())
        assert scans[w]["reflex"]["order"] == 1.0  # рефлекс < «больно» < сознание (ZEP-44)
        # латентности по такту: линии задержки дуги (ZEP-56), с зачатия — устройство, не опыт
        assert 1 <= scans[w]["reflex"]["lat_hurt"] < scans[w]["reflex"]["lat_consciousness_nest"]
    assert scans[BIRTH]["pred_err"] < 0.5 * scans[0]["pred_err"]
    assert (
        scans[BIRTH]["reflex"]["foreign"] > scans[0]["reflex"]["foreign"] + 0.3
    )  # своё ждёт, толчок — «не я»
    assert scans[BIRTH]["surprise"] > 2 * scans[0]["surprise"]
    # зонды ума (ZEP-45)
    for s in scans.values():
        assert s["curiosity"]["habituation"] < 0.5  # к повторам ценность угасает
        assert 1 <= s["memory"]["span"] <= 3  # слотов три, ситуация занята всегда
        assert s["memory"]["hold"] > 0  # фокус после события держится (рост — в медленном тесте)
    assert scans[BIRTH]["heart"]["skill"] > 0 > scans[0]["heart"]["skill"]  # ждёт удар


@pytest.mark.slow
def test_ultrasound_three_seeds_full_womb():
    """Полная утроба, 3 отложенных сида: на каждом сиде к рождению родительская метакогниция ожидает кадр лучше,
    сильнее удивлён невозможному и лучше предвидит, куда уплывёт пятно (в среднем на 0,1+);
    зонды ума (ZEP-45): SEEKING восстанавливается к новому, невозможное дольше держится
    в фокусе рабочей памяти, сердце родительская метакогниция ждёт лучше, чем «будет как сейчас»;
    ZEP-32: правило физики (упругость × масса) по удивлению растёт к рождению на каждом сиде,
    в среднем больше чем на 0,05 (480 клипов, кросс-валидация: разброс прироста сида ≈ 0,03, ZEP-59)."""
    gain, physics = [], []
    for seed in HELDOUT_SEEDS:
        sets = scan_sets(seed)
        s = {w: scan(t, sets) for w, t in gestate(seed, weeks=(0, BIRTH))}
        assert s[BIRTH]["pred_err"] < 0.3 * s[0]["pred_err"]
        assert s[BIRTH]["surprise"] > 5 * s[0]["surprise"]
        assert (
            s[BIRTH]["reflex"]["foreign"] > s[0]["reflex"]["foreign"] and s[BIRTH]["reflex"]["order"] == 1.0
        )
        gain.append(s[BIRTH]["probes"]["предвидение"] - s[0]["probes"]["предвидение"])
        physics.append(s[BIRTH]["probes"]["физика"] - s[0]["probes"]["физика"])
        assert gain[-1] > 0
        assert physics[-1] > 0
        assert s[BIRTH]["curiosity"]["dishabituation"] > 2 * s[0]["curiosity"]["dishabituation"]
        hold = {w: s[w]["memory"]["hold"] - s[w]["memory"]["hold_possible"] for w in (0, BIRTH)}
        assert hold[BIRTH] > hold[0] + 5
        assert s[BIRTH]["heart"]["skill"] > 0 > s[0]["heart"]["skill"]
    assert np.mean(gain) > 0.1
    assert np.mean(physics) > 0.05


def test_one_life_cycle_milestones_see_the_same_parent_as_ultrasound():
    """ZEP-37: родительская метакогниция при рождении одна — что для вех (born), что на последнем срезе УЗИ.
    Рост не зависит от того, какие недели смотрят."""
    clips = small_womb(SEED)
    *_, (w, scanned) = gestate(SEED, clips, weeks=(0, 12, BIRTH))
    assert w == BIRTH
    assert fingerprint(born(SEED, clips)) == fingerprint(scanned)
    with pytest.raises(ValueError):
        next(gestate(SEED, clips, weeks=(5,)))
