from pathlib import Path

from milestones.mental_age import BIRTH_WEEKS, GESTATION, LADDER, gestation, main, mental_age
from parent.gestation import BIRTH

ROOT = Path(__file__).resolve().parents[2]


def test_ladders_monotonic_and_unique():
    for ladder in (LADDER, GESTATION):
        months = [s.months for s in ladder]
        assert months == sorted(months) and len(set(months)) == len(months)
        ids = [m for s in ladder for m in s.milestones]
        assert len(ids) == len(set(ids))


def test_same_milestones_on_both_axes():
    def ids(lad):
        return {m for s in lad for m in s.milestones}

    assert ids(LADDER) == ids(GESTATION)


def test_conception_and_budding_before_birth():
    assert gestation({})["months"] == 0  # зачатие засчитано всегда
    assert GESTATION[-1].milestones == ("1.5",)  # почкование последним
    assert GESTATION[-1].months < BIRTH_WEEKS  # и до рождения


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


def test_birth_week_is_the_same_as_gestation():
    """Срок рождения один: в ментальном возрасте и в вынашивании родительской метакогниции (ZEP-37)."""
    assert BIRTH == BIRTH_WEEKS
