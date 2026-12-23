# ZEP-51: CI: быстрый required-check pytest (≤3 мин)

- Статус: Done
- Веха: Стадия 0 — инфраструктура
- Создана: 2026-12-18T08:33:48.749Z
- Закрыта: 2026-12-18T10:17:17.778Z
- Связь (related, inbound): ZEP-60 CI: старый heavy не держит новый коммит PR

## Что

Ускорить job `pytest` в `.github/workflows/tests.yml`: один PR, модуль CI + tests/.

## Зачем

Автомерж ждёт обязательную проверку `pytest` 4–6 мин на каждый коммит. Замер 18.12: установка pip ≈ 52 с, `pytest -m "not slow"` ≈ 4–5 мин; 6 тестов = ⅔ времени, из них 5 модулей заново растят один и тот же ствол `born(HELDOUT_SEEDS[0])` (\~20–25 с каждый). Плюс каждый коммит PR гонялся дважды (push + pull_request).

## Модуль

CI (`.github/workflows/tests.yml`), `tests/` (общий помощник `tests/newborn.py`), `requirements.txt`.

## Критерии приёмки

* Given PR, When CI стартует, Then job `pytest` (имя не меняется) идёт ≤ 3 мин.
* Given те же тесты и пороги, When `pytest -m "not slow" -n auto`, Then все 145 проходят, ни один не помечен skip/slow заново.
* Given коммит в ветку PR, When push, Then workflow запускается один раз (pull_request), старый прогон отменяется.

## Зависит от / блокирует

—

## Definition of Done

Код + тесты зелёные + линтеры зелёные + вехи/пороги и prereg не тронуты + Linear Done.

>>> Agent notes

* pytest-xdist `-n auto`, OMP/OPENBLAS/MKL_NUM_THREADS=1 (без этого воркеры душат друг друга).
* uv вместо pip (astral-sh/setup-uv, кэш).
* `tests/newborn.py`: один `born(seed)` на процесс, наружу deepcopy.
* push только на main; concurrency cancel-in-progress для PR.
* Локально (4 ядра): 4:07 → 1:29.

>>>
