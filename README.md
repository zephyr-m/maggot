# Опарыш: родительская метакогниция и отростки

Опарыш (Maggot) — цифровой мозг, который растёт по стадиям развития, как обычный ребёнок: утроба → рождение → первые месяцы. В утробе (Pymunk + Gymnasium) он учится на общей родительской метакогниции (predictive coding, только numpy), а правила мира держит явно: у каждого правила есть автор, у автора есть вес доверия. Сначала растёт одна голова (метакогниция), к 36 нед от неё отпочковываются ещё две (сознание и подсознание), и в мир он выходит с тремя головами. Голов всегда ровно три: новое умение — навык одной из них.

После рождения он живёт в 3D-комнате (MuJoCo): тело ToddlerBot с кистью на 4 пальца, два глаза 64×64, настоящие сканы вещей и поляна. Мама — Zephyr: говорит с ним вживую, а Maggot слушает, смотрит, учит слова и отвечает своим голосовым трактом.

- 📜 Спецификация: [spec/architecture_trunk_and_branches.md](spec/architecture_trunk_and_branches.md)
- 🗺️ Карта модулей: [спека §18](spec/architecture_trunk_and_branches.md#18-карта-модулей-zep-40-18122026), с кодом её сверяет `tools/archcheck.py`
- 📊 Результаты и история v0–v4: [docs/results.md](docs/results.md), журнал [docs/lab_journal.html](docs/lab_journal.html)
- 🔒 Пререгистрация H1–H5: [prereg/PREREGISTRATION.md](prereg/PREREGISTRATION.md). на запечатанных 2001–2010 подтверждены H1 (стадия 1 повторилась, [results/confirm_H1.csv](results/confirm_H1.csv)) и H2 (почкование, [results/confirm_H2.csv](results/confirm_H2.csv)); H3 опровергнута: 1.3 в потолке и с одним каналом ([results/confirm_H3.csv](results/confirm_H3.csv)), и H3′ без потолка тоже: +0,6 п. п. на 3001–3010 ([results/confirm_H3p.csv](results/confirm_H3p.csv))

## Где мы сейчас

- 🤰 Утроба пройдена на отложенных сидах 1001–1003: вехи 1.0–1.5 и сон С1–С4; на 36 нед три головы отпочковались и разошлись (1.5).
- 👶 Рождение: веха 2.0 пройдена — новый мир не обваливает ожидание, быстрая память учит его за день, ночи переносят день.
- 👀 Первые месяцы, вехи как есть: 2.3 зрение дозревает ✅, 2.5 «это сделал я» ✅, 2.7′ тянуться и брать ✅, 2.8 повтор слова «криво-косо» ✅; 2.1 связка граней, 2.4 связка «что», 2.6 «тяжёлое бьёт сильнее» — ❌ (записаны как есть). Подробно — [docs/results.md](docs/results.md).
- 🗣️ Живой режим: разговор с мамой в 3D-комнате, совместное внимание (клик по предмету — мамин взгляд), тяга к маме (скучает и зовёт, утешает голос и объятие), сны комнаты двумя глазами.
- 🧠 Одна жизнь: весь мозг — один файл `data/mother/life/`, каждая сессия продолжает того же малыша, после правки кода мозг переносится (Net2Net), а не рождается заново; после сессии — ночь.

```
python -m milestones.mental_age
📅 срок от зачатия (рождение 38): 36 нед (почкование: заложенные головы специализируются)
🧠 ментальный возраст: 24 мес (разделение функций, конец сенсомоторной стадии)
```

Шкала развития: [спека §5](spec/architecture_trunk_and_branches.md#5-развитие-от-одной-головы-к-трём) (стадии и головы) и [spec/mental_age.md](spec/mental_age.md) (две оси: срок в неделях и ментальный возраст в месяцах).

## Поговорить с Maggot на своём компьютере

Нужны [uv](https://docs.astral.sh/uv/getting-started/installation/), микрофон и колонки. Одна команда — дальше откроется вкладка браузера с окном Rerun и кнопкой «Начать разговор»:

```
git clone https://github.com/zephyr-m/maggot && cd maggot
uv run --group mother python -m runs.live data/mother/s001 --seed 1001 --minutes 20
```

Чему он научился: `uv run python -m runs.live.report data/mother`. Первый запуск один раз рождает мозг и качает модели комнаты (несколько минут). Каждая новая сессия — новая папка: `s002`, `s003`…

## Карта

Слои сверху вниз, нижний не импортирует верхний (`.importlinter`). Подробно, с тестами и задачами, — в [§18](spec/architecture_trunk_and_branches.md#18-карта-модулей-zep-40-18122026).

| Узел | Что внутри |
|---|---|
| `runs/` | единственная точка входа: конфиг, чекпоинт, журнал CSV; эксперименты в `runs/experiments/` |
| `ultrasound/` | УЗИ: срезы родительской метакогниции по неделям срока, только читает родительскую метакогницию |
| `milestones/` | вехи 1.0–1.5, С1–С4, замороженные пороги, ментальный возраст |
| `milestones/baselines/` | соперники вех, игрушечные эталоны, SB3 в утробе |
| `heads/` | головы: метакогниция, места под три головы с 4 нед; в такт — через порт |
| `parent/` | родительская метакогниция, поток «где», сон, SEEKING, вынашивание |
| `parent/mind/` | внимание и выбор игры, правила с автором, рабочая память и такт |
| `spine/` | спинной мозг: рефлексы, «больно»; в петле тела утробы, наверх — что почувствовал |
| `worlds/` | единственный источник опыта: утроба, волны, лепет, сердце, сцены |
| `worlds/postnatal/mother/` | речь матери (ZEP-33): сцены → голос Zephyr (запись или вживую, `live`, ZEP-79) → Whisper → слова у сцены → журнал 61 ч; `python -m worlds.postnatal.mother`, [§20](spec/architecture_trunk_and_branches.md#20-речь-матери-zep-33-18122026) |
| `prereg/` | пререгистрация и запечатанные сиды 2001–2010 |

Вне слоёв: `tools/` (archcheck), `tests/`, `kaggle/` (запуск на Kaggle), `archive/` (архив v0–v4, заморожен, ZEP-39), `results/`, `docs/`.

## Как запустить

```
uv sync --frozen && source .venv/bin/activate  # ровно версии из uv.lock (ZEP-112); ещё --group heavy / lint / mother
python -m runs.run runs/stage1.json       # ~3 мин: вехи, сон, SEEKING на 3 сидах → results/parent_stage1.json
python -m runs.run runs/ultrasound.json   # ~1 мин: УЗИ от зачатия до рождения → results/ultrasound.{json,png}
python -m runs.run runs/birth.json        # ~30 мин на сид: веха 2.0 «рождение» → results/birth.json
python -m runs.run runs/heavy.json        # ~3 мин: веха 2.6 «тяжёлое бьёт сильнее» → results/heavy.json
python -m runs.run runs/what.json         # ~4 мин: вехи 2.4 и 2.4′ «связка что» → results/what.json
python -m runs.run runs/words.json        # веха 2.2 «первые слова» = H4 на сессиях мамы data/mother → results/words.json
python -m runs.live data/mother/s001 --seed 1001  # говорить с Maggot в 3D-комнате: окно Rerun — оба глаза, луч взгляда, какое слово ждёт, повторяет слово вслух; окно во вкладке браузера, клик по предмету — мамин взгляд ; рядом окно MuJoCo — комната как 3D-игра, двойной клик — тот же мамин взгляд (--flat — 2D, --quiet — молча, --native — своё окно, --no-game — без MuJoCo)
python -m runs.run runs/agency.json       # ~20 с: веха 2.5 «это сделал я» (мобиль) → results/agency.json
python -m runs.run runs/hands.json        # ~30 мин: 2.5 на руках в 3D (ToddlerBot, мобиль, лента) → results/hands.json
python -m runs.run runs/reach.json        # ~2 мин: 2.7 тянуться и брать (лепет к цели, хватательный рефлекс) → results/reach.json
python -m runs.run runs/reach_prime.json  # ~2 мин: 2.7′ то же без забывания в модели руки → results/reach_prime.json
python -m runs.run runs/voice.json        # ~5 мин: 2.8 повтор криво-косо (голосовой тракт, слышит себя) → results/voice.json
python -m runs.run runs/dreams3d.json     # ~1 мин: сны 3D-комнаты двумя глазами → results/dreams3d_<сид>.png
python -m runs.run runs/permanence.json  # ~10 мин: 2.9 постоянство объекта (прятки под тряпкой, Baillargeon) → results/permanence.json
python -m runs.run runs/vision.json       # ~1 мин: веха 2.3 «зрение дозревает» → results/vision.json
python -m runs.run runs/binding.json      # ~3 мин на сид: вехи 2.1 «связка граней» и 2.1′ без подсказки → results/binding.json
python -m runs.run runs/nights.json       # ~10 мин на сид: ночи после рождения → results/nights.json
python -m runs.run runs/v4.json           # воспроизвести ночной v4 и сверить с results/
python -m runs.run runs/sb3.json          # PPO/A2C/random в утробе, IQM по rliable
python -m pytest -m "not slow" -n auto    # ~1.5 мин (pytest-xdist)
python -m pytest -m slow                  # вехи на 3 отложенных сидах + PPO
mlflow ui --backend-store-uri sqlite:///runs/out/mlflow.db  # все прогоны runs.run: коммит, сиды, метрики, картинки УЗИ
```

Мозг сида при рождении растёт один раз и лежит в кэше `runs/out/brains` (ключ — код `parent/`, `spine/`, `worlds/`); сиды идут параллельно (`MAGGOT_JOBS=1` — по одному).

Подтверждение пререгистрации (`confirm`) идёт тем же `runs.run` и открывает запечатанные сиды только с `--unseal`. Видеокарта не нужна.

## Вехи и пререгистрация

- Пороги вех заморожены в `milestones/thresholds.py`, хеш сверяет тест: порог меняется только отдельным коммитом с причиной.
- Веха проходит на отложенных сидах 1001–1003: среднее не ниже порога, худший сид не хуже порога больше чем на 1 п. п.; сводка с IQM и 95% CI (rliable).
- Гипотезы H1–H5 и план анализа зарегистрированы до прогона (шаблон OSF). Сиды 2001–2010 запечатаны, каждая гипотеза открывает их один раз; отклонения пишутся в `prereg/DEVIATIONS.md`.

## CI и линтеры

- `pytest`: быстрые тесты на каждый PR и push в main, параллельно (`-n auto`, ZEP-51); обязательная проверка для main. Мозги сидов при рождении — из кэша (`runs/out/brains` в actions/cache), утробу заново не растим.
- Пакеты — ровно версии из `uv.lock` (ZEP-112): CI ставит `uv sync --frozen`, `lint` проверяет `uv lock --check` (lock совпадает с `pyproject.toml`), Dependabot (экосистема uv) правит lock; Kaggle и Modal ставят из того же lock. torch (только heavy) — CPU-сборка закреплённой версии вне lock.
- `lint`: Ruff строго, «один путь» и один форматтер `ruff format`; слои (import-linter); Saltic-архитектура (`tools/archcheck.py`: модуль ≤ 512 строк, узел ≤ 8 детей, `PASSPORT.toml` у каждого пакета, карта §18 совпадает с кодом); копии (pylint duplicate-code); мёртвый код (vulture); workflow-файлы (actionlint).
- `saltic`: компилятор Saltic закреплённой версии, сборка и запуск hello (`tools/install_saltic.sh`, заметки для агентов — [CLAUDE.md](CLAUDE.md)).
- `heavy` (~15 мин, для мержа не обязателен): только каждую ночь, вручную или по метке `heavy` на PR. Новый коммит PR отменяет heavy старого (ZEP-60). Вехи на 3 сидах, стадия 1 при дозах сна 1 и ½, v4, SB3, УЗИ.
- Сторож PR (ZEP-61, `watchdog`, каждые 15 мин и после мержа в main): сам перезапускает не стартовавший или зависший CI (workflow_dispatch, без личного токена), обновляет отставшую ветку, отменяет устаревшие прогоны; конфликт, красный CI 30+ мин и несмёрженный зелёный PR — метки `stuck`/`conflict` и комментарий в PR. `tests` поддерживает очередь мержа (`merge_group`).
- Modal без очереди (ZEP-108, `modal`): 16 ядер, цифры как у официального прогона на процессоре; метка `modal` на PR (метка `kaggle` гонит Kaggle и Modal вместе — берём первый итог) или Actions → modal → Run workflow. `tools/modal_run.py`: образ с пакетами кэшируется, модели — в томе `maggot-cache`. Ключ — секреты `MODAL_TOKEN_ID` + `MODAL_TOKEN_SECRET`.
- Kaggle с видеокартой (ZEP-108, `kaggle`): кнопка Actions → kaggle → Run workflow (конфиг, ветка) или метка `kaggle` на PR (конфиги `runs/*.json` из PR). `tools/kaggle_run.py` кладёт ноутбук `kaggle/run_kaggle.py` с GPU, ждёт и скачивает журнал и `results/` в артефакт. Зависимости и модели 3D-комнаты — готовые: ноутбук `kaggle/deps_kaggle.py` собирает их раз на хеш `uv.lock` (цепочка ноутбуков, kernel chaining). Ключ — секреты `KAGGLE_API_TOKEN` или `KAGGLE_USERNAME` + `KAGGLE_KEY`.
- Автоматизации PR (ZEP-58): `pr-title` — в заголовке PR есть `ZEP-NN`; `stale` — метка через 3 дня без движения (метка `keep` — не трогать); Dependabot раз в неделю, патчи и миноры экшенов мержатся сами.
- Любое исключение в линтерах — только со ссылкой на задачу ZEP-NN, закрыл задачу — убери исключение.

Локально: `uv sync --frozen --group lint`, затем `ruff format . && ruff check .`, `PYTHONPATH=. lint-imports`, `python tools/archcheck.py`, `python -m vulture`.

## Правила проекта

- 🚫 Никаких готовых видео-датасетов (IntPhys, Physion и подобные): родительская метакогниция растёт только на своём мире ([спека §11](spec/architecture_trunk_and_branches.md#11-правило-данных-никаких-готовых-видео-18122026)).
- Модуль доводится до целого в одной задаче: код, тесты, строка в карте §18, паспорт, спека, Linear.
- Крупный этап стартует только после одобренного Zephyr питча Shape Up ([docs/pitches/](docs/pitches/TEMPLATE.md)); мелкие задачи — Job Story в Linear.

## Лицензия

Код — [Apache License 2.0](LICENSE). Сторонние модели (ToddlerBot — CC BY-NC-SA 4.0, сканы GSO и Objaverse — CC BY, Poly Haven — CC0) и зависимости под GPL-3.0 (VocalTractLab, espeak-ng) в репозиторий не входят и остаются под своими лицензиями: [NOTICE](NOTICE).
