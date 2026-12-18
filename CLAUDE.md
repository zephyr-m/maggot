# Maggot — заметки для агентов

## Saltic

Компилятор Saltic (язык Zephyr, github.com/zephyr-m/saltic) ставится одной командой:

```bash
tools/install_saltic.sh          # печатает путь: .cache/saltic/saltic
.cache/saltic/saltic prog.saltic out 134217728 x86_64 && ./out
```

- Аргументы: исходник, выходной файл, куча в байтах, цель (`x86_64`, `arm64`, `rv64`, `rv32i`).
- Обёртка сама задаёт `SALTIC_HOME` (модули `io`, `core`… из архива релиза).
- Версия и sha256 закреплены в `tools/install_saltic.sh`; дымовая проверка — `tools/saltic/smoke.sh` (job `saltic` в CI).
- Язык: README и `soul/canonical/` в `.cache/saltic/sdk/`. В `drum` переменная `beat` — индекс.

## Брифы: питч и Job Story

- **Крупный этап** (веха, новый диск, больше одного PR) стартует только после одобренного
  Zephyr питча Shape Up: `docs/pitches/<этап>.md` по шаблону `docs/pitches/TEMPLATE.md`
  (Problem, Appetite, Solution, Rabbit holes, No-gos). Одобрение — слова Zephyr в поле
  «Одобрено». Без него — только питч на ревью, код этапа не пишем.
- Перед одобрением — интервью: teach-back (пересказ спеки этапа своими словами) и
  Example Mapping (правила → конкретные примеры → вопросы) в разделе «Интервью» питча.
  Правки Zephyr вносятся в питч, открытые вопросы закрываются до одобрения.
- Реализуем видение из питча. Развилка, которой в питче нет, — вопрос Zephyr, а не своё решение.
- **Мелкая задача** в Linear: бриф — Job Story («Когда …, я хочу …, чтобы …») в разделе «Что/Зачем».
