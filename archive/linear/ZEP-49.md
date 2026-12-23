# ZEP-49: Saltic: x86_64-компилятор отдельным файлом в GitHub Release

- Статус: Done
- Веха: Стадия 0 — инфраструктура
- Создана: 2026-12-18T07:53:30.784Z
- Закрыта: 2026-12-18T07:58:04.439Z
- Связь (related, outbound): ZEP-48 tools: установка компилятора Saltic и CI saltic-smoke
- Связь (related, inbound): ZEP-50 Saltic README: пример Actor берёт элемент по индексу beat

## Что

`release.yml` в zephyr-m/saltic прикладывает к релизу `saltic-<ver>-compiler-x86_64-linux` и его `.sha256`. Один PR.

## Зачем

Архив релиза исключает x86_64-компилятор, а ссылка `bootstrap/saltic` в нём битая. Агентам и CI на x86-64 нечего скачать из Releases.

## Модуль

zephyr-m/saltic: `.github/workflows/release.yml` (только публикация, архив не меняется).

## Критерии приёмки

* Given тег релиза, When release.yml публикует, Then в ассетах есть `saltic-<ver>-compiler-x86_64-linux` и `.sha256`.
* Given скачанный файл, When `sha256sum -c`, Then OK.

## Зависит от / блокирует

Связано с ZEP-48.

## Definition of Done

PR смержен, следующий релиз содержит компилятор, Linear Done.
