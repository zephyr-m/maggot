"""Возраст Опарыша по трём осям, отсчёт от зачатия.

  📅 срок: недели от зачатия до рождения (GESTATION, опора на развитие мозга плода);
  🧠 ментальный возраст: навыки утробы → возраст ребёнка (LADDER, месяцы);
  👶 после рождения: вехи 2.x → месяцы жизни, когда ребёнок это умеет (POSTNATAL, ZEP-124).
Зачатие = неделя 0: инициализация родительской метакогниции. Рождение = 38 нед, веха 2.0, три головы.

Правило как базальный уровень в шкалах Бейли: возраст = верхняя ступень
лестницы, для которой пройдены все вехи этой ступени и всех ниже.
Пропуск на любой ступени останавливает счёт, даже если выше что-то прошло.

    python -m milestones.mental_age                       # все results/*.json
    python -m milestones.mental_age path/to/results.json

Спецификация и источники: spec/mental_age.md.
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Step:
    months: float  # LADDER: возраст ребёнка, мес; GESTATION: недели от зачатия
    milestones: tuple  # id вех, все должны пройти
    label: str
    source: str  # опора в психологии развития


# Только измеряемые сегодня вехи. Будущие ступени — в spec/mental_age.md.
LADDER = (
    Step(
        0,
        ("1.0", "1.1"),
        "места голов; привыкание к повтору",
        "мозговые пузыри; Bayley-4 habituation; Colombo 1993",
    ),
    Step(3, ("1.2",), "перцептивные категории", "Quinn & Eimas 1996"),
    Step(5, ("1.3",), "нарушение ожидания: постоянство, твёрдость", "Baillargeon 1987; Spelke 1992"),
    Step(9, ("S1", "S2", "S3", "S4"), "консолидация во сне", "Seehagen 2015; Friedrich 2015"),
    Step(20, ("1.4",), "метакогниция: знает, что не знает", "Goupil, Romand-Monnier & Kouider 2016"),
    Step(
        24,
        ("1.5",),
        "разделение функций, конец сенсомоторной стадии",
        "Piaget, sensorimotor 6; Bayley-4 24 mo",
    ),
)

BIRTH_WEEKS = 38

# Срок в утробе: вынашивание цифровое, растим мозг, а не тело. Поэтому опоры
# в развитии мозга плода. Неделя 0 (зачатие) засчитана всегда.
GESTATION = (
    Step(0, (), "зачатие: инициализация родительской метакогниции", "—"),
    Step(4, ("1.0",), "места под три головы: есть, молчат, основу не меняют", "три мозговых пузыря, 4 нед"),
    Step(24, ("1.1",), "кора получает вход, привыкание плода", "Kostović & Judaš 2010; Hepper & Leader 1996"),
    Step(27, ("1.2",), "кора различает стимулы", "Kostović & Judaš 2010"),
    Step(30, ("1.3",), "реакция коры на рассогласование (MMN плода)", "Draganova et al. 2005"),
    Step(32, ("S1", "S2", "S3", "S4"), "циклы сна плода", "Nijhuis et al. 1982"),
    Step(34, ("1.4",), "первая голова оценивает себя", "—, аналог"),
    Step(36, ("1.5",), "почкование: заложенные головы специализируются", "spec §5"),
    Step(BIRTH_WEEKS, ("2.0",), "🎂 рождение с тремя головами, «на руках»", "веха 2.0, ZEP-76"),
)

# После рождения: месяц жизни, к которому обычный ребёнок это умеет (ZEP-124; места на лестнице —
# гипотеза по литературе, spec/mental_age.md). Рождение (2.0) — месяц 0 и основание оси.
POSTNATAL = (
    Step(0, ("2.0",), "родился: мир не сломал, оправился", "Brazelton NBAS"),
    Step(1, ("2.1",), "звук и картинка одного события — вместе", "Lewkowicz 2010; Bahrick & Lickliter 2000"),
    Step(2, ("2.3",), "следит глазами за предметом", "von Hofsten & Rosander 1997"),
    Step(3, ("2.5", "2.6"), "«это сделал я»: дёргает ножкой мобиль", "Rovee-Collier 1980, 1999"),
    Step(4, ("2.4", "2.9"), "что звучит; спрятанное не исчезает", "Bahrick 2001; Baillargeon 1987"),
    Step(5, ("2.7",), "тянется и хватает", "von Hofsten 1991"),
    Step(6, ("2.8",), "повторяет звуки мамы криво-косо", "Kuhl & Meltzoff 1996; Oller 2000"),
)

# Другая постановка той же вехи (новая гипотеза, свой прогон): засчитывается, если прошла она.
VARIANTS = {"2.1": ("2.1′",), "2.4": ("2.4′",), "2.5": ("2.5h",), "2.7": ("2.7′",)}

ALIASES = {"С1": "S1", "С2": "S2", "С3": "S3", "С4": "S4"}  # кириллица → латиница


def _passed(results):
    out = {}
    for k, v in results.items():
        ok = v.get("passed") if isinstance(v, dict) else v
        out[ALIASES.get(k, k)] = bool(ok)
    for m, alts in VARIANTS.items():
        if any(out.get(a) for a in alts):
            out[m] = True
    return out


def postnatal(results):
    """Месяцы после рождения по вехам 2.x. Шкала та же, что у mental_age."""
    return mental_age(results, ladder=POSTNATAL)


def variants(results):
    """Строки «2.7 ❌ · 2.7′ ✅» для вех, у которых есть другая постановка."""
    passed = {ALIASES.get(k, k): v.get("passed") if isinstance(v, dict) else v for k, v in results.items()}
    mark = {True: "✅", False: "❌", None: "—"}
    return [
        " · ".join(f"{k} {mark[passed.get(k)]}" for k in (m, *alts))
        for m, alts in VARIANTS.items()
        if any(k in passed for k in (m, *alts))
    ]


def collect(root):
    """Все вехи из results/*.json (верхний уровень: {id: {"passed": …}})."""
    out = {}
    for path in sorted(Path(root).glob("*.json")):
        data = json.loads(path.read_text())
        if isinstance(data, dict):
            out |= {k: v for k, v in data.items() if isinstance(v, dict) and "passed" in v}
    return out


def gestation(results):
    """Срок от зачатия, недели. Шкала та же, что у mental_age."""
    return mental_age(results, ladder=GESTATION)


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
        "next": None
        if blocker is None
        else {"months": blocker[0].months, "label": blocker[0].label, "missing": blocker[1]},
        "above_basal": sorted(
            m for s in ladder[ladder.index(blocker[0]) + 1 :] for m in s.milestones if passed.get(m)
        )
        if blocker
        else [],
    }


def fmt(age, unit="мес", title="🧠 ментальный возраст"):
    if age["months"] is None:
        head = f"{title}: не оценено"
    else:
        head = f"{title}: {age['months']:g} {unit} ({age['label']})"
    if age["next"]:
        n = age["next"]
        head += f"\n➡️ следующая ступень {n['months']:g} {unit}: нужны {', '.join(n['missing'])}"
    if age["above_basal"]:
        head += f"\n⚠️ пройдены выше пропуска (не засчитаны): {', '.join(age['above_basal'])}"
    return head


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    res = json.loads(Path(argv[0]).read_text()) if argv else collect(Path(__file__).parent.parent / "results")
    g, age, life = gestation(res), mental_age(res), postnatal(res)
    print(fmt(g, "нед", f"📅 срок от зачатия (рождение {BIRTH_WEEKS})"))
    print(fmt(age))
    print(fmt(life, "мес", "👶 после рождения"))
    for line in variants(res):
        print(f"  {line}")
    return {
        "gestation_weeks": g["months"],
        "mental_months": age["months"],
        "postnatal_months": life["months"],
        "gestation": g,
        "mental": age,
        "postnatal": life,
    }


if __name__ == "__main__":
    main()
