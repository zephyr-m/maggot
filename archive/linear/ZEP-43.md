# ZEP-43: MLflow: трекинг прогонов, УЗИ и вех

- Статус: Done
- Веха: Стадия 0 — инфраструктура
- Создана: 2026-12-18T06:27:40.229Z
- Закрыта: 2026-12-18T07:58:49.101Z
- Приоритет: Medium
- Связь (related, outbound): ZEP-4 0.3 Журнал прогонов и воспроизведение теста v4
- Связь (related, outbound): ZEP-35 Аудит: один проход родительской метакогниции без обучения и одно τ
- Связь (related, outbound): ZEP-34 Аудит: мир утробы собрать в worlds/
- Связь (related, outbound): ZEP-37 Аудит: один жизненный цикл родительской метакогниции (вехи = УЗИ)
- Связь (blockedBy, inbound): ZEP-38 Аудит: один драйвер прогонов (runs/) для всего
- Связь (related, inbound): ZEP-46 README: витрина проекта по текущему main
- Ссылка: https://github.com/zephyr-m/maggot/pull/34 — PR 34: MLflow трекинг (ZEP-43)

## Что

Локальный MLflow в `runs/`: каждый прогон `python -m runs.run` пишет в MLflow коммит, конфиг, сиды, метрики, вердикты и артефакты.

## Зачем

Журнал CSV (ZEP-4) не даёт сравнивать прогоны и смотреть картинки УЗИ. Нужна одна витрина прогонов, привязанная к коммиту. Спека §19 (трекинг), §18 (карта модулей, узел `runs`).

## Модуль

`runs/` (слой runs, верхний), новый модуль `runs/tracking.py`, паспорт `runs/PASSPORT.toml`.

## Критерии приёмки

* Given конфиг stage1, When `python -m runs.run CONFIG --out DIR`, Then в `DIR/mlflow.db` есть run с тегом `mlflow.source.git.commit` = git hash, параметрами конфига и сидами.
* Given строка журнала (веха × сид), When `journal.append`, Then та же строка уходит в MLflow метриками `<веха>/<метрика>` с шагом = сид и `<веха>/passed`.
* Given прогон УЗИ с `params.results`, When прогон кончился, Then картинка и сводка УЗИ, журнал CSV, конфиг и чекпоинт лежат артефактами run.
* Given `MAGGOT_MLFLOW=0`, When прогон, Then MLflow не трогается, CSV пишется как раньше.
* Given прогон упал, Then run закрыт со статусом FAILED.

## Зависит от / блокирует

Зависит от ZEP-38 (Done).

## Definition of Done

Код + тесты + спека §18–19 + PASSPORT.toml + линтеры зелёные + УЗИ/вехи не просели + Linear Done.

>>> Agent notes

Отступление от исходного текста: file store `mlruns/` в MLflow 3.x в режиме maintenance и по умолчанию бросает исключение, поэтому бэкенд — SQLite `OUT/mlflow.db`, артефакты в `OUT/mlartifacts/`. Kaggle: OUT = /kaggle/working. Телеметрия MLflow выключена. Смотреть: `mlflow ui --backend-store-uri sqlite:///runs/out/mlflow.db`.

>>>
