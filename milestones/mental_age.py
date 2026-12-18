"""Ментальный возраст Опарыша: вехи → эквивалент возраста ребёнка.

Правило как базальный уровень в шкалах Бейли: возраст = верхняя ступень
лестницы, для которой пройдены все вехи этой ступени и всех ниже.
Пропуск на любой ступени останавливает счёт, даже если выше что-то прошло.

    python -m milestones.mental_age                       # results/trunk_stage1.json
    python -m milestones.mental_age path/to/results.json

Спецификация и источники: spec/mental_age.md.
"""
import json
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Step:
    months: float          # эквивалент возраста ребёнка, мес.
    milestones: tuple      # id вех, все должны пройти
    label: str
    source: str            # опора в психологии развития


# Только измеряемые сегодня вехи. Будущие ступени — в spec/mental_age.md.
LADDER = (
    Step(0, ("1.1",), "привыкание к повтору", "Bayley-4 habituation; Colombo 1993"),
    Step(3, ("1.2",), "перцептивные категории", "Quinn & Eimas 1996"),
    Step(5, ("1.3",), "нарушение ожидания: постоянство, твёрдость",
         "Baillargeon 1987; Spelke 1992"),
    Step(9, ("S1", "S2", "S3", "S4"), "консолидация во сне",
         "Seehagen 2015; Friedrich 2015"),
    Step(20, ("1.4",), "метакогниция: знает, что не знает",
         "Goupil, Romand-Monnier & Kouider 2016"),
    Step(24, ("1.5",), "разделение функций, конец сенсомоторной стадии",
         "Piaget, sensorimotor 6; Bayley-4 24 mo"),
)

ALIASES = {"С1": "S1", "С2": "S2", "С3": "S3", "С4": "S4"}  # кириллица → латиница


def _passed(results):
    out = {}
    for k, v in results.items():
        ok = v.get("passed") if isinstance(v, dict) else v
        out[ALIASES.get(k, k)] = bool(ok)
    return out


def mental_age(results, ladder=LADDER):
    """results: {id вехи: bool | {"passed": bool, ...}}. Нет записи = не пройдена."""
    passed = _passed(results)
    reached, blocker = None, None
    for step in ladder:
        missing = [m for m in step.milestones if not passed.get(m, False)]
        if missing:
            blocker = (step, missing)
            break
        reached = step
    return {
        "months": None if reached is None else reached.months,
        "label": "не оценено" if reached is None else reached.label,
        "next": None if blocker is None else {
            "months": blocker[0].months, "label": blocker[0].label,
            "missing": blocker[1]},
        "above_basal": sorted(m for s in ladder[ladder.index(blocker[0]) + 1:]
                              for m in s.milestones if passed.get(m)) if blocker else [],
    }


def fmt(age):
    if age["months"] is None:
        head = "🥚 ментальный возраст: не оценено"
    else:
        m = age["months"]
        head = f"🧠 ментальный возраст: {m:g} мес ({age['label']})"
    if age["next"]:
        n = age["next"]
        head += f"\n➡️ следующая ступень {n['months']:g} мес: нужны {', '.join(n['missing'])}"
    if age["above_basal"]:
        head += f"\n⚠️ пройдены выше пропуска (не засчитаны): {', '.join(age['above_basal'])}"
    return head


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    path = Path(argv[0]) if argv else Path(__file__).parent.parent / "results" / "trunk_stage1.json"
    age = mental_age(json.loads(path.read_text()))
    print(fmt(age))
    return age


if __name__ == "__main__":
    main()
