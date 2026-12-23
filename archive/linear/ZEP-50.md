# ZEP-50: Saltic README: пример Actor берёт элемент по индексу beat

- Статус: Done
- Веха: Стадия 0 — инфраструктура
- Создана: 2026-12-18T07:56:10.736Z
- Закрыта: 2026-12-18T07:58:18.316Z
- Связь (related, outbound): ZEP-49 Saltic: x86_64-компилятор отдельным файлом в GitHub Release

## Что

Пример Actor в README saltic: `beat` — индекс, элемент берётся через `group.get(costs, beat)`. Один PR.

## Зачем

Пример тратил 0, 1, 2 вместо 5, 7, 40 и печатал «pip: осталось 27», а README обещает «осталось 18 / pip устал».

## Модуль

zephyr-m/saltic: README.md.

## Критерии приёмки

* Given пример из README, When собрать `bootstrap/saltic … x86_64` и запустить, Then вывод «NotEnoughEnergy: нужно 40 / pip: осталось 18 / pip устал».

## Definition of Done

PR смержен, пример собирается и печатает обещанное, Linear Done.
