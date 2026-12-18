from pathlib import Path

from milestones.mental_age import LADDER, main, mental_age

ROOT = Path(__file__).parent.parent


def test_ladder_monotonic_and_unique():
    months = [s.months for s in LADDER]
    assert months == sorted(months) and len(set(months)) == len(months)
    ids = [m for s in LADDER for m in s.milestones]
    assert len(ids) == len(set(ids))


def test_nothing_passed():
    age = mental_age({})
    assert age["months"] is None and age["next"]["missing"] == ["1.1"]


def test_all_passed():
    ids = {m: True for s in LADDER for m in s.milestones}
    age = mental_age(ids)
    assert age["months"] == LADDER[-1].months and age["next"] is None


def test_gap_stops_count():
    # 1.3 провалена: 1.4 и сон выше пропуска не засчитываются.
    res = {"1.1": True, "1.2": True, "1.3": False, "1.4": True,
           "S1": True, "S2": True, "S3": True, "S4": True}
    age = mental_age(res)
    assert age["months"] == 3
    assert age["next"]["missing"] == ["1.3"]
    assert "1.4" in age["above_basal"]


def test_cyrillic_sleep_ids_and_dict_results():
    res = {"1.1": {"passed": True}, "1.2": {"passed": True}, "1.3": {"passed": True},
           "С1": True, "С2": True, "С3": True, "С4": {"passed": False}}
    age = mental_age(res)
    assert age["months"] == 5 and age["next"]["missing"] == ["S4"]


def test_current_results_file():
    # Сейчас пройдены 1.1–1.4 и С1–С4, 1.5 ждёт почкования (1.G).
    age = main([str(ROOT / "results" / "trunk_stage1.json")])
    assert age["months"] == 20
    assert age["next"]["missing"] == ["1.5"]
