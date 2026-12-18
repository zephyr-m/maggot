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
