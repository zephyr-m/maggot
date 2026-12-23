# ZEP-62: Почкование PR 1: ствол → родительская метакогниция, диалог → сознание

- Статус: Done
- Веха: Почкование — 36 нед
- Создана: 2026-12-18T13:11:37.257Z
- Закрыта: 2026-12-18T13:22:04.613Z
- Родитель: ZEP-17
- Связь (related, inbound): ZEP-63 Почкование PR 2: диск heads/, места голов на 4 нед, порт в такте, веха 1.0
- Ссылка: https://github.com/zephyr-m/maggot/pull/56 — PR 56: переименования почкования

## Что

Переименовать «ствол» в «родительскую метакогницию» (пакет `trunk/` → `parent/`, класс `Trunk` → `Parent`) и голову «диалог» в «сознание» — один PR, без смены поведения.

## Зачем

Решения Zephyr 2 и 9 в питче `docs/pitches/budding.md` (PR 1 из 5). Спека §5, §6, §14, §15, §17, §18.

## Модуль

`parent/` (бывший `trunk/`), `parent/mind`; затронуты импорты `spine/`, `worlds/`, `milestones/`, `ultrasound/`, `runs/`, `tests/`; конфиги `.importlinter`, `[tool.archcheck]`, PASSPORT.toml, vulture, pylint, CI.

## Критерии приёмки

* Given репозиторий после PR, When ищем `trunk` в коде (кроме архива, prereg, имени файла спеки и старых результатов), Then совпадений нет.
* Given вехи 1.1–1.4 и УЗИ на сидах 1001–1003, When запускаем pytest, Then числа и вердикты те же, что до PR.
* Given `.importlinter` и archcheck, When запускаем lint job, Then зелёные со слоем `parent`.
* Given `thresholds.py`, When считаем хеш порогов, Then он не изменился.
* Given запечатанный `prereg/PREREGISTRATION.md`, When смотрим diff, Then он не тронут, а соответствие имён записано в `prereg/DEVIATIONS.md`.

## Зависит от / блокирует

Часть ZEP-17. Блокирует PR 2 почкования (`heads/`).

## Definition of Done

Код + тесты + спека + PASSPORT.toml + линтеры зелёные + УЗИ/вехи не просели + Linear Done.
