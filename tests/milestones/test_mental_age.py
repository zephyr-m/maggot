from pathlib import Path

from milestones.mental_age import (
    BIRTH_WEEKS,
    GESTATION,
    LADDER,
    POSTNATAL,
    gestation,
    main,
    mental_age,
    postnatal,
    variants,
)
from parent.gestation import BIRTH

ROOT = Path(__file__).resolve().parents[2]


def test_ladders_monotonic_and_unique():
    for ladder in (LADDER, GESTATION, POSTNATAL):
        months = [s.months for s in ladder]
        assert months == sorted(months) and len(set(months)) == len(months)
        ids = [m for s in ladder for m in s.milestones]
        assert len(ids) == len(set(ids))


def test_same_milestones_on_both_axes():
    def ids(lad):
        return {m for s in lad for m in s.milestones}

    assert ids(LADDER) | {"2.0"} == ids(GESTATION)  # срок кончается рождением (ZEP-124)


def test_conception_and_budding_before_birth():
    assert gestation({})["months"] == 0  # зачатие засчитано всегда
    assert GESTATION[-2].milestones == ("1.5",)  # почкование перед рождением
    assert GESTATION[-2].months < BIRTH_WEEKS == GESTATION[-1].months  # рождение — 38 нед, веха 2.0
    assert GESTATION[-1].milestones == ("2.0",)


def test_nothing_passed():
    age = mental_age({})
    assert age["months"] is None and age["next"]["missing"] == ["1.0", "1.1"]


def test_all_passed():
    ids = {m: True for s in LADDER for m in s.milestones}
    age = mental_age(ids)
    assert age["months"] == LADDER[-1].months and age["next"] is None


def test_gap_stops_count():
    # 1.3 провалена: 1.4 и сон выше пропуска не засчитываются.
    res = {
        "1.0": True,
        "1.1": True,
        "1.2": True,
        "1.3": False,
        "1.4": True,
        "S1": True,
        "S2": True,
        "S3": True,
        "S4": True,
    }
    age = mental_age(res)
    assert age["months"] == 3
    assert age["next"]["missing"] == ["1.3"]
    assert "1.4" in age["above_basal"]


def test_cyrillic_sleep_ids_and_dict_results():
    res = {
        "1.0": {"passed": True},
        "1.1": {"passed": True},
        "1.2": {"passed": True},
        "1.3": {"passed": True},
        "С1": True,
        "С2": True,
        "С3": True,
        "С4": {"passed": False},
    }
    age = mental_age(res)
    assert age["months"] == 5 and age["next"]["missing"] == ["S4"]


def test_places_of_heads_block_the_count():
    """Веха 1.0 (места голов, 4 нед) — основание обеих осей: без неё не засчитано ничего выше."""
    res = {m: True for s in LADDER for m in s.milestones} | {"1.0": False}
    assert mental_age(res)["months"] is None
    assert gestation(res)["months"] == 0
    assert "1.4" in mental_age(res)["above_basal"]


def test_current_results_file():
    # Сейчас пройдены 1.0–1.5 и С1–С4 (почкование, ZEP-66): лестница стадии 1 пройдена.
    out = main([str(ROOT / "results" / "parent_stage1.json")])
    assert out["gestation_weeks"] == 36 and out["mental_months"] == 24
    assert out["mental"]["next"] is None
    assert out["postnatal_months"] is None  # в этом файле рождения нет


def test_birth_week_is_the_same_as_gestation():
    """Срок рождения один: в ментальном возрасте и в вынашивании родительской метакогниции (ZEP-37)."""
    assert BIRTH == BIRTH_WEEKS


def test_birth_counts_at_38_weeks():
    """Given 2.0 пройдена, When считаем срок, Then рождение в 38 нед."""
    womb = {m: True for s in LADDER for m in s.milestones}
    assert gestation(womb)["months"] == 36
    assert gestation(womb | {"2.0": True})["months"] == BIRTH_WEEKS
    assert postnatal(womb | {"2.0": True})["months"] == 0


def test_postnatal_age_by_last_passed_step():
    """Given вехи 2.x, When считаем, Then месяцы — по последней ступени, FAIL возраст не прибавляет."""
    res = {
        "2.0": True,
        "2.1": True,
        "2.3": True,
        "2.5": True,
        "2.6": True,
        "2.4": False,
        "2.9": True,
        "2.7": True,
    }
    age = postnatal(res)
    assert age["months"] == 3 and age["next"]["missing"] == ["2.4"] and age["above_basal"] == ["2.7"]
    assert postnatal(res | {"2.1": False})["months"] == 0


def test_variant_counts_and_both_are_shown():
    """Другая постановка вехи (2.7′, 2.5h) засчитывается, а в выводе видны обе."""
    res = {"2.0": True, "2.1": False, "2.1′": True, "2.3": True, "2.5": False, "2.5h": True, "2.6": True}
    assert postnatal(res)["months"] == 3
    assert "2.5 ❌ · 2.5h ✅" in variants(res) and "2.1 ❌ · 2.1′ ✅" in variants(res)


def test_all_results_now():
    """Без аргумента — все results/*.json: рождение есть, утроба та же."""
    out = main([])
    assert out["gestation_weeks"] == BIRTH_WEEKS and out["mental_months"] == 24
    assert out["postnatal_months"] is not None
