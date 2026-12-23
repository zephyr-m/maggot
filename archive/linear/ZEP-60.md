# ZEP-60: CI: старый heavy не держит новый коммит PR

- Статус: Done
- Веха: Стадия 0 — инфраструктура
- Создана: 2026-12-18T12:51:40.425Z
- Закрыта: 2026-12-18T12:59:04.400Z
- Связь (related, outbound): ZEP-51 CI: быстрый required-check pytest (≤3 мин)
- Связь (related, outbound): ZEP-59 Толчки в утробе гасят рост «физики» УЗИ у сида 1002
- Ссылка: https://github.com/zephyr-m/maggot/pull/52 — PR 52

## Что

Когда в PR приходит новый коммит, прогон heavy со старого коммита отменяется, и новый CI стартует сразу.

## Зачем

Когда я пушу в PR новый коммит, я хочу, чтобы CI нового коммита стартовал сразу, чтобы автомерж не ждал \~15 мин устаревший heavy. PR 51 так простоял 25 мин: у `tests` есть `concurrency` с `cancel-in-progress`, но у job heavy условие `always()`, а GitHub не отменяет такие job при отмене прогона, поэтому новый прогон стоял в pending (снят только force-cancel).

## Модуль

`.github/workflows/tests.yml` (CI), README (строка про CI).

## Критерии приёмки

* Given heavy старого коммита идёт, When в PR пушат новый коммит, Then старый прогон отменяется целиком (и heavy тоже), новый стартует без ожидания.
* Given ночной schedule или workflow_dispatch, When `changes` пропущен, Then heavy всё равно запускается (`!cancelled()` вместо `always()`).
* actionlint зелёный.

## Зависит от / блокирует

—

## Definition of Done

Workflow + README + actionlint зелёный + Linear Done.
