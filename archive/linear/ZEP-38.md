# ZEP-38: Аудит: один драйвер прогонов (runs/) для всего

- Статус: Done
- Веха: Стадия 0 — инфраструктура
- Создана: 2026-12-18T05:48:17.782Z
- Закрыта: 2026-12-18T07:22:18.428Z
- Приоритет: High
- Связь (related, outbound): ZEP-4 0.3 Журнал прогонов и воспроизведение теста v4
- Связь (related, outbound): ZEP-31 Пререгистрация гипотез (OSF)
- Связь (related, outbound): ZEP-20 Ментальный возраст: вехи → возраст ребёнка
- Связь (blocks, outbound): ZEP-43 MLflow: трекинг прогонов, УЗИ и вех
- Связь (related, inbound): ZEP-41 Стиль «один путь»: убрать исключения Ruff
- Ссылка: https://github.com/zephyr-m/maggot/pull/28 — PR 28

Стадию 1 гоняют два разных драйвера, и часть экспериментов идёт мимо `runs/`.

* `experiments/trunk_stage1.py` пишет `results/trunk_stage1.json`, агрегирует через `suite.run`, сон через `make_sleeper` (со сновидениями).
* `runs/run.py stage1` пишет журнал и чекпоинт, агрегирует сам, сон через `SleepingTrunk` напрямую.
* Ментальный возраст читает только json из `experiments`, журнал прогонов ему не идёт.
* УЗИ (`experiments/ultrasound.py`), SEEKING и подтверждающий прогон H1–H5 на запечатанных сидах не имеют эксперимента в `runs` (нет конфига, журнала, чекпоинта, Kaggle).
* `run_v4` перезаписывает эталон в `results/` и потом восстанавливает его.

Цель: `runs` — единственная точка входа. Эксперименты `stage1`, `ultrasound`, `confirm` (пререг). `results/*.json` и ментальный возраст строятся из журнала. `experiments/trunk_stage1.py` и `experiments/ultrasound.py` — тонкие обёртки или удалены.

Готово, когда `results/trunk_stage1.json` и `results/ultrasound.json` пересобираются одной командой `python -m runs.run`, и тест сверяет их с кодом.
