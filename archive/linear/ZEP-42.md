# ZEP-42: Узел ≤8 детей: разбить milestones/ и tests/

- Статус: Done
- Веха: Стадия 0 — инфраструктура
- Создана: 2026-12-18T05:55:48.215Z
- Закрыта: 2026-12-18T10:06:43.307Z
- Приоритет: Low
- Связь (related, outbound): ZEP-34 Аудит: мир утробы собрать в worlds/
- Связь (related, outbound): ZEP-40 Аудит: карта модулей в спеке и тест слоёв
- Связь (blocks, outbound): ZEP-17 1.G Почкование через Net2Net
- Связь (related, inbound): ZEP-47 worlds/: разложить на подпакеты «до рождения» и «после рождения» (узел ≤8 детей)
- Ссылка: https://github.com/zephyr-m/maggot/pull/40 — PR 40

Правило архитектуры (Saltic): у узла не больше 8 детей. Проверяет `tools/archcheck.py` в CI (PR 20).

Сейчас нарушают:

* `milestones/` — 12 модулей. Естественное деление: `milestones/stage1/` (m1_1…m1_5), `milestones/sleep`, общие инструменты (seeds, suite, metrics, thresholds, stimuli). `stimuli` уходит в `worlds/` по ZEP-34.
* `tests/` — 14 модулей (15 после PR 19). Разложить по модулям: `tests/trunk/`, `tests/worlds/`, `tests/milestones/`, `tests/runs/`.

Оба записаны исключениями в `[tool.archcheck]` в `pyproject.toml`. Готово, когда исключений нет, тесты и вехи проходят, хеш порогов не меняется ([thresholds.py](<http://thresholds.py>) переносить отдельным коммитом с причиной или оставить на месте).
