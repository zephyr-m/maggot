"""Тесты вех стадии 1 и вех сна.

Здесь проверяется сам стенд (родительская метакогниция из 1.C — в test_parent.py):
игрушечный эталон проходит каждую веху (порог достижим), а соперник
не проходит (тест не пустой).
"""

import numpy as np
import pytest

from milestones import seeds, thresholds
from milestones.baselines.rivals import CopyLast, OnlineAutoencoder, PixelEmbed
from milestones.baselines.toys import MemoryPredictor, PhysicsProbeEmbed, ToySleeper
from milestones.stage1 import m1_0_nest as m10
from milestones.stage1 import m1_1_habituation as m11
from milestones.stage1 import m1_2_bateson as m12
from milestones.stage1 import m1_3_violation as m13
from milestones.stage1 import m1_4_calibration as m14
from milestones.stage1 import m1_5_budding as m15
from milestones.stage1 import sleep
from milestones.stage2 import m2_0_birth as m20
from milestones.stage2 import m2_1_binding as m21
from milestones.stage2 import m2_4_what as m24
from milestones.stage2 import m2_5_agency as m25
from milestones.stage2 import m2_6_heavy as m26
from milestones.thresholds import HELDOUT_SEEDS
from worlds import scenes

SEED = HELDOUT_SEEDS[0]


# ---------- 1.1 ----------
def test_1_1_reference_passes():
    r = m11.check(lambda s: MemoryPredictor(), SEED)
    assert r.passed, r
    assert r.details["frozen"]["drop_pp"] < 1  # замороженная сеть не привыкает


@pytest.mark.parametrize("rival", [CopyLast, OnlineAutoencoder])
def test_1_1_rivals_fail(rival):
    assert not m11.check(lambda s: rival(), SEED, with_rivals=False).passed


# ---------- 1.2 ----------
def test_1_2_reference_passes_pixels_fail():
    r = m12.check(lambda s: PhysicsProbeEmbed(), SEED)
    assert r.passed, r
    assert not m12.check(lambda s: PixelEmbed(), SEED).passed


# ---------- 1.3 ----------
def _womb_trained(seed, n=300):
    return MemoryPredictor().fit(scenes.voe_possible_clips(np.random.default_rng(seed + 1), n))


def test_1_3_reference_passes_copylast_fails():
    r = m13.check(_womb_trained, SEED, per_kind=10)
    assert r.passed, r
    assert not m13.check(lambda s: CopyLast(), SEED, per_kind=10).passed


def test_1_3_random_parent_fails():
    # «случайно инициализированная родительская метакогниция»: память из шума, а не из утробы
    def rand(seed):
        rng = np.random.default_rng(seed)
        return MemoryPredictor().fit([rng.random((16, 16, 16)).astype(np.float32) for _ in range(50)])

    assert not m13.check(rand, SEED, per_kind=10).passed


# ---------- 1.0 ----------
def test_1_0_silent_places_pass_talking_copies_fail():
    """Места молчат и основу не трогают — проходит; места-копии метакогниции говорят — нет;
    место, которое пишет в родительскую метакогницию, — нет."""
    p = np.random.default_rng(SEED).uniform(size=40)
    assert m10.check(np.zeros((40, 2)), "a", "a", p, p, 4).passed
    assert not m10.check(np.c_[p, p], "a", "a", p, p, 4).passed
    assert not m10.check(np.zeros((40, 2)), "a", "b", p, p, 4).passed
    assert not m10.check(np.zeros((40, 2)), "a", "a", p, p + 1e-3, 4).passed


# ---------- 1.4 ----------
def _calib_data(seed, n=4000):
    rng = np.random.default_rng(seed)
    d = rng.normal(0, 1.5, n)  # трудность сцены
    p_good = 1 / (1 + np.exp(d))  # истинная P(ошибка мала)
    good = rng.random(n) < p_good
    errors = np.where(good, rng.uniform(0, 1, n), rng.uniform(1, 2, n))
    return p_good, -3 * d, errors  # логиты самоуверенны в 3 раза


def test_1_4_calibrated_head_passes_raw_fails():
    p, logits, err = _calib_data(SEED)
    assert m14.check(p, logits, err, SEED, tau=1.0).passed
    raw = 1 / (1 + np.exp(-logits))
    assert not m14.check(raw, logits, err, SEED, tau=1.0).passed
    # константа калибрована (ECE мала), но слепа: острота её ловит
    flat = np.full(len(err), float(np.mean(err < 1.0)))
    r = m14.check(flat, logits, err, SEED, tau=1.0)
    assert r.metrics["ece"] < 0.05 and not r.passed


# ---------- 1.5 ----------
def test_1_5_distinct_heads_pass_copies_fail():
    rng = np.random.default_rng(SEED)
    hib = {"drop_pp": True, "auc": True, "ece": False}
    before = {"drop_pp": 95.0, "auc": 0.9, "ece": 0.04}
    after_ok = {"drop_pp": 94.0, "auc": 0.89, "ece": 0.041}
    distinct = [rng.normal(size=(300, 32)) for _ in range(3)]
    assert m15.check(distinct, [0.8, 0.7, 0.6], [0.7, 0.6, 0.6], before, after_ok, hib).passed
    x = rng.normal(size=(300, 32))
    copies = [x, x + 0.01 * rng.normal(size=x.shape), x]
    assert not m15.check(copies, [0.8, 0.7, 0.6], [0.7, 0.6, 0.6], before, after_ok, hib).passed
    forgot = dict(after_ok, ece=0.05)  # +25% относительных
    assert not m15.check(distinct, [0.8, 0.7, 0.6], [0.7, 0.6, 0.6], before, forgot, hib).passed


# ---------- С1–С4 ----------
def test_sleep_suite_good_sleeper_passes():
    res = sleep.run_suite(ToySleeper)
    assert all(r.passed for r in res.values()), {k: str(v) for k, v in res.items()}


def test_sleep_suite_catches_bad_sleepers():
    no_gain = sleep.run_suite(lambda s: ToySleeper(s, gain=0.5))
    assert not no_gain["S1"].passed and not no_gain["S2"].passed
    harmful = sleep.run_suite(lambda s: ToySleeper(s, harm=3.0))
    assert not harmful["S4"].passed
    restless = sleep.run_suite(lambda s: ToySleeper(s, residual=0.5))
    assert not restless["S3"].passed


# ---------- полный прогон на 3 отложенных сидах ----------
@pytest.mark.slow
@pytest.mark.parametrize(
    "check,kw",
    [
        (m11.check, {"make_model": lambda s: MemoryPredictor()}),
        (m12.check, {"make_encoder": lambda s: PhysicsProbeEmbed()}),
        (m13.check, {"make_model": _womb_trained}),
    ],
)
def test_reference_passes_on_heldout_seeds(check, kw):
    r = seeds.run(check, **kw)
    assert r.passed, (str(r), r.details["per_criterion"])
    assert "iqm" in next(iter(r.details["summary"].values()))


def test_m2_0_birth_verdicts():
    """2.0: эталон не тронут, мир не обваливает ожидание, ошибка падает, утроба не забыта, сердце ждём."""
    womb = {"floor": 0.0027, "birth": 0.0039, "end": 0.0040}
    world = {"floor": 0.0021, "birth": 0.0031, "end": 0.0027}
    t = np.linspace(0, 6, 50)
    heart = (np.sin(t), np.sin(t) + 0.1)
    ok = m20.check("a", "a", womb, world, heart)
    assert ok.passed and ok.metrics["excess_ratio"] == pytest.approx(10 / 12)
    assert not m20.check("a", "b", womb, world, heart).passed  # эталон тронут
    assert not m20.check("a", "a", womb, {**world, "end": 0.0030}, heart).passed  # не вернулась
    assert not m20.check("a", "a", womb, {**world, "birth": 0.0060}, heart).passed  # обвал
    assert not m20.check("a", "a", {**womb, "end": 0.0045}, world, heart).passed  # забыл утробу
    assert not m20.check("a", "a", womb, world, (np.sin(t), np.cos(3 * t))).passed  # сердце не ждёт


def test_m2_1_binding_verdicts():
    """2.1: грани в такт отличает от сдвинутых, перенос картинка↔форма, лучше необученной."""
    good = {"picture": 0.95, "shape": 0.96, "transfer": 0.98}
    rand = {"picture": 0.55, "shape": 0.5, "transfer": 0.5}
    assert m21.check(good, rand).passed
    assert not m21.check({**good, "picture": 0.6}, rand).passed  # не связал звук с картинкой
    assert not m21.check({**good, "transfer": 0.6}, rand).passed  # нет переноса
    assert not m21.check(good, {**rand, "shape": 0.9}).passed  # необученная не хуже


def test_m2_4_what_verdicts():
    """2.4: через зрение своя картинка узнаётся, глаза эталона хуже, перемешанные — случай."""
    good = {"vision": 0.8, "eyes": 0.55, "shuffled": 0.5}
    assert m24.check(good).passed
    assert not m24.check({**good, "vision": 0.6}).passed
    assert not m24.check({**good, "eyes": 0.75}).passed
    assert not m24.check({**good, "shuffled": 0.7}).passed  # контроль подсказывает


def test_m2_4_prime_same_criteria():
    """2.4′: те же пороги, что у 2.4, своё имя; день длиннее, чем у 2.4."""
    good = {"vision": 0.8, "eyes": 0.55, "shuffled": 0.5}
    assert m24.check(good, m24.NAME_PRIME).name == m24.NAME_PRIME
    assert m24.check(good, m24.NAME_PRIME).passed == m24.check(good).passed
    assert thresholds.WHAT_PRIME_DAY_MINUTES > thresholds.WHAT_DAY_MINUTES


def test_m2_6_heavy_verdicts():
    """2.6: подменённая громкость удивляет через зрение; без вида — случай."""
    good = {"vision": 85.0, "eyes": 70.0, "blind": 50.0}
    assert m26.check(good).passed
    assert not m26.check({**good, "vision": 74.0}).passed
    assert not m26.check({**good, "eyes": 84.0}).passed
    assert not m26.check({**good, "blind": 70.0}).passed


def test_m2_5_agency_verdicts():
    """2.5: привязанный толкает чаще при обучении, спаренный — нет."""
    tied, yoked = [0.07, 0.14, 0.06], [0.07, 0.07, 0.07]
    assert m25.check(tied, yoked).passed
    assert not m25.check([0.07, 0.09, 0.07], yoked).passed  # не выучил (< 1,5)
    assert not m25.check(tied, [0.07, 0.13, 0.07]).passed  # спаренный тоже толкает чаще
    assert m25.check(tied, yoked, m25.HANDS).name == m25.HANDS  # на руках — те же пороги (ZEP-105)


def test_m2_1_decoupled_verdicts():
    """2.1′: случайные головы на уровне случая, обученная отрывается по обеим граням."""
    good, chance = {"picture": 0.8, "shape": 0.8}, [{"picture": 0.5, "shape": 0.5}] * 3
    assert m21.check_decoupled(good, chance).passed
    assert not m21.check_decoupled({**good, "picture": 0.58}, chance).passed  # картинка не связала
    hint = [{"picture": 0.75, "shape": 0.5}] * 3  # тест подсказывает случайным
    assert not m21.check_decoupled({"picture": 1.0, "shape": 0.8}, hint).passed
