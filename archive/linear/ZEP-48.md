# ZEP-48: tools: установка компилятора Saltic и CI saltic-smoke

- Статус: Done
- Веха: Стадия 0 — инфраструктура
- Создана: 2026-12-18T07:53:25.036Z
- Закрыта: 2026-12-18T07:59:29.150Z
- Связь (related, inbound): ZEP-49 Saltic: x86_64-компилятор отдельным файлом в GitHub Release

## Что

Агенты и CI maggot получают компилятор Saltic одной командой: `tools/install_saltic.sh` + job `saltic` в CI + раздел в CLAUDE.md. Один PR.

## Зачем

Агенты (Claude в терминале) должны уметь писать и запускать программы на Saltic рядом с Python. Сейчас компилятора в окружении нет.

## Модуль

`tools/` (вне пакетов, без паспорта), `.github/workflows/tests.yml`, `CLAUDE.md`. Слои не затрагиваются.

## Критерии приёмки

* Given чистый Linux x86-64, When `tools/install_saltic.sh`, Then компилятор лежит в `.cache/saltic/saltic`, sha256 совпадает с закреплённым.
* Given неверный sha256, When установка, Then скрипт падает с ошибкой и не оставляет файл.
* Given установленный компилятор, When CI job `saltic` собирает `tools/saltic/hello.saltic`, Then бинарник запускается и печатает ожидаемую строку.

## Зависит от / блокирует

Связано с ZEP-задачей «Saltic: x86_64-компилятор в релиз».

## Definition of Done

Код + проверка в CI + CLAUDE.md + линтеры зелёные + Linear Done.
