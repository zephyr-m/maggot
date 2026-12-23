# ZEP-47: worlds/: разложить на подпакеты «до рождения» и «после рождения» (узел ≤8 детей)

- Статус: Done
- Веха: Стадия 0 — инфраструктура
- Создана: 2026-12-18T07:38:42.289Z
- Закрыта: 2026-12-18T10:06:44.187Z
- Связь (related, outbound): ZEP-42 Узел ≤8 детей: разбить milestones/ и tests/
- Связь (related, outbound): ZEP-33 Речь матери: Zephyr говорит с Опарышем
- Связь (related, outbound): ZEP-22 Постнатальные каналы входа: картинка, звук, форма (SDF)
- Ссылка: https://github.com/zephyr-m/maggot/pull/40 — PR 40

## Что

Разложить `worlds/` на подпакеты по времени жизни: до рождения (waves, heartbeat, babbling, womb, womb_env, physics2d) и после рождения (mother, будущие каналы ZEP-22), общее (render16, scenes) оставить в корне. Один PR.

## Зачем

С ZEP-33 у `worlds/` 9 детей при пределе 8 (правило Saltic, `tools/archcheck.py`). Сейчас это исключение `children_exceptions.worlds` в pyproject.toml. ZEP-22 добавит ещё каналы. Спека §12 (каналы до и после рождения).

## Модуль

`worlds/` (слой worlds), паспорта подпакетов, импорты в trunk/, milestones/, ultrasound/, runs/, baselines/, tests/.

## Критерии приёмки

* Given archcheck, When запускаю, Then у `worlds/` ≤8 детей и исключения worlds нет.
* Given весь набор тестов и вехи, When прогоняю, Then всё зелёное, числа вех не изменились (переезд без смены поведения).

## Зависит от / блокирует

Связана с ZEP-33 (добавила worlds/mother), ZEP-22, ZEP-42 (то же для milestones/ и tests/).

## Definition of Done

Код + тесты + спека + PASSPORT.toml + линтеры зелёные + УЗИ/вехи не просели + Linear Done.
