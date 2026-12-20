# Живой Maggot целиком: карта по arc42

Шаблон — [arc42](https://github.com/arc42/arc42-template) (12 разделов). Карта снята **с кода**
`main` @ 2c7c66d (20.12, после PR 150), а не по памяти. Предмет карты — живой режим
`python -m runs.live` и всё, что его кормит и проверяет. Утроба и вехи стадии 1 — только там,
где живой режим от них зависит.

Сверка с кодом: граф импортов — [`live-imports.dot`](live-imports.dot) (pydeps, команда в §5).
Пересобрал граф — сравни его с §5. Ребро, которого нет в карте, означает, что карта устарела.

Здесь только описание, кода в этой правке нет. Дыры собраны в §11, и каждая привязана к сценарию из §6.
Чинить их начнём после одобрения Zephyr, одним питчем.

---

## 1. Введение и цели

**Что это.** Maggot (Опарыш) — мозг, который растёт как обычный ребёнок: утроба, рождение,
первые месяцы. Живой режим — это «день с мамой». Zephyr говорит в микрофон. Maggot смотрит
3D-комнату двумя глазами, связывает услышанное слово со сценой и повторяет слово своим трактом.
Он скучает, спит и видит сны. Весь мозг живёт **одной жизнью**: один файл, и каждая сессия его продолжает.

**Главные цели качества** (по словам Zephyr):

| # | Цель | Откуда |
|---|---|---|
| Q1 | Прожитое не теряется: ни при выходе, ни при сбое, ни при правке кода | питч life.md, ZEP-118/119/125/132 |
| Q2 | Сбой не молчит: если что-то упало, это видно сразу | ZEP-61, слова Zephyr 20.12 |
| Q3 | Ориентир — обычный ребёнок; три головы, новых голов нет | CLAUDE.md, spec §3 |
| Q4 | Посчитанное не считаем заново (кэш), готовое прежде своего | правило 19.12 |
| Q5 | Zephyr ничего не делает руками: одна команда запуска | CLAUDE.md |

**Кто участвует.** Zephyr — мама, автор и единственный пользователь. Агенты разработки — код и PR.
Агент задачника — Linear.

## 2. Ограничения

- Python 3.12, зависимости в `pyproject.toml` и `uv.lock`; группа `mother` (микрофон, Whisper, Rerun, gradio)
  нужна только на ПК Zephyr.
- Физика и картинка — MuJoCo; на ПК рисует GPU, в CI и на Modal — llvmpipe (EGL).
- Архитектура: слои import-linter `worlds ← spine ← parent ← heads ← … ← runs`, модуль не длиннее 512 строк,
  у узла не больше 8 детей, у каждого пакета есть PASSPORT.toml (tools/archcheck.py).
- Ровно три головы: метакогниция, сознание, подсознание. Новые умения — навыки внутри этих голов.
- `data/` не в git: голос и жизнь лежат только на ПК Zephyr.
- Бюджет речи — 61 ч опыта после рождения (prereg §6.1), его проверяет `journal.check_budget`.
- Пороги вех заморожены (FROZEN_SHA256 + DEVIATIONS); сиды 2001–2010 и 3001–3010 запечатаны.

## 3. Контекст и границы

```mermaid
flowchart LR
  Z([Zephyr — мама]) -- голос --> MIC[микрофон]
  Z -- клик и двойной клик --> UI[вкладка браузера Rerun / окно MuJoCo]
  MIC --> M[[живой Maggot<br/>runs.live]]
  UI --> M
  M -- повтор слова --> SPK[колонки]
  M -- глаза, сны, панель «Жизнь» --> UI
  M <--> DATA[(data/mother/<br/>сессии + life/)]
  W[Whisper<br/>faster-whisper] --- M
  ASSETS[(модели комнаты:<br/>ToddlerBot, сканы GSO/Objaverse,<br/>Poly Haven)] -- один раз качаются --> M
  GH[GitHub CI / Modal / Kaggle] -- вехи на свежем сиде --> RES[(results/*.json)]
```

Снаружи у живого Maggot только микрофон, колонки, вкладка браузера и окно MuJoCo.
Вехи (milestones) проверяют **не его жизнь**, а свежего сида той же породы (см. §6.7 и §11).

## 4. Стратегия решения

- **Одна жизнь** — словарь состояния (state dict) в `life.npz` и дерево JSON. Классы загружаются по имени,
  pickle не используется. Перенос после правки кода — шаги в стиле Alembic плюс Net2Net-расширение (`life.fit`).
- **Время — по сэмплам микрофона**: один блок длится 0,1 с. В этом же такте мир догоняет кадры, а пульс, тоска и сон делают шаг.
- **Навыки — в головах**: слова (`heads.binding.Words`) и голос (`heads.consciousness.Voice`) относятся к сознанию.
  Тоска (`Longing`), сон (`Sleep`) и сны (`Dreamer`) относятся к подсознанию. Зрение (`heads.vision.Vision`) — навык сознания.
- **Пульс** — замороженная копия родительской метакогниции. Её SEEKING даёт удивление, любопытство и скуку.
- **Вехи** — отдельные прогоны `runs.run CONFIG` на свежем мозге сида из кэша `runs.brains`.

## 5. Строительные блоки

### 5.1 Уровень 1: пакеты

```mermaid
flowchart TB
  subgraph runs
    live[runs.live — живой режим]
    run[runs.run — вехи]
    brains[runs.brains — кэш мозга сида]
  end
  heads[heads — три головы и их навыки]
  parent[parent — родительская метакогниция]
  ultrasound[ultrasound — УЗИ и день комнаты для снов]
  subgraph worlds
    room3d[worlds.room3d — комната, тело, глаза, тракт]
    mother[worlds.postnatal.mother — запись, Whisper, расписание, журнал]
    world2d[worlds.postnatal.world — 2D-мир]
  end
  live --> heads & parent & room3d & mother & world2d & brains & ultrasound
  run --> brains --> parent
  heads --> parent
```

### 5.2 Уровень 2: `runs/live`

| Модуль | Что делает | Чьё состояние трогает |
|---|---|---|
| `__init__.py` | `main` (запуск, потоки, выход), `talk` (день), `Mind` (такт, слово, тоска, сон), `Room3D`, `Flat`, `_Tap`, `Mute` | words, longing, sleep (через doze), dreamer.day |
| `life.py` | `Life` (open, grow, save, night, close_day), `birth`, `fit`, encode/decode, `Scene`, `seeing` | весь файл жизни |
| `migrations.py` | `STEPS` — шаги переноса | дерево файла жизни при открытии |
| `speaker.py` | `Speaker` — повтор, зов и похвала в своём потоке | consciousness/voice |
| `doze.py` | `tire`, `sleepy`, `doze` — давление сна и дневной сон | subconscious/sleep, dreamer, words |
| `pulse.py` | `Pulse` — копия родителя, только смотрит | своя копия, в жизнь не пишет |
| `window.py` | `Rerun` (лог в окно), `browser` (gradio-rerun: кнопки, клики) | ничего |
| `game.py` | `Game` — окно MuJoCo, двойной клик, свет во сне | `room.model.vis.headlight` |
| `report.py` | `vitals` (панель «Жизнь») и CLI `python -m runs.live.report` | только читает |

Граф импортов `runs/live` — [`live-imports.dot`](live-imports.dot). Стрелка `A -> B` в нём значит «B импортирует A».
Пересобрать граф:

```bash
uvx --from pydeps pydeps runs/live --only runs.live heads parent ultrasound worlds.room3d worlds.postnatal \
  --max-module-depth 3 --max-bacon 2 --no-output --show-dot --noshow > docs/architecture/live-imports.dot
```

Что граф показал при снятии карты: `runs.live.life` тянет `parent`, `heads.{bud,meta,nest,vision,subconscious}`,
`ultrasound.dreams` и `runs.brains`. `report` импортирует `life`. Других связей внутри `runs.live`
нет: все модули сходятся в `__init__`.

### 5.3 Части мозга в жизни (`life.parts`)

С ZEP-140 в `life.parts` только `parent` и три головы; «голова/навык» ниже — навык в `skills` своей головы (`Life.get`).

| Часть | Класс | Кто растит | Работает в живом режиме? |
|---|---|---|---|
| `parent` | `parent.parent.Parent` | `birth` ← `runs.brains.brain(seed)` | только копией в `Pulse`, сам не учится |
| `metacognition` | `heads.meta.ConfidenceHead` | `birth` (почкование 1.5) | **нет** |
| `subconscious` | почка подсознания | `birth` | **нет** |
| `consciousness` | почка сознания | `birth` | **нет** |
| `consciousness/vision` | `heads.vision.Vision` (SFA) | `birth` на дне комнаты | да: каждый кадр |
| `consciousness/scene` | `runs.live.life.Scene` | `birth` | да: масштаб признаков |
| `consciousness/words` | `heads.binding.Words` | `talk` | да: каждое слово, ночь, дневной сон |
| `consciousness/voice` | `heads.consciousness.Voice` | `Speaker` (лепет 150) | да: повтор, похвала |
| `subconscious/longing` | `heads.subconscious.Longing` | `birth`, `talk` | да: каждый блок |
| `subconscious/dreamer` | `heads.subconscious.Dreamer` | `birth` (день комнаты) | да: кадр раз в 1 с, ночь, сны |
| `subconscious/sleep` | `heads.subconscious.Sleep` | `birth`, `talk` | да: каждый блок |

## 6. Сценарии времени выполнения

### 6.1 Первый запуск и рождение

```mermaid
sequenceDiagram
  participant Z as Zephyr
  participant M as runs.live.main
  participant J as mother.journal
  participant L as Life
  participant B as runs.brains
  Z->>M: python -m runs.live data/mother/s001 --seed 1001
  M->>J: fresh(dir) — занятая папка → следующая sNNN
  M->>J: check_budget(61 ч)
  M->>L: Life.open(data/mother, seed) — файла нет
  M->>L: birth(life, seed)
  L->>B: brain(seed) — из кэша joblib или растёт утроба
  L->>L: почкование (metacognition, subconscious, consciousness)
  L->>L: room_day(seed) → Vision.learn, Scene, Dreamer
  M->>M: fetch_room() — тело, сканы, поляна (один раз)
  M->>M: Pulse(parent), Room3D, Rerun, Speaker (лепет ~3 мин)
  M->>Z: вкладка браузера, кнопка «Начать разговор»
```

### 6.2 Такт микрофона (каждые 0,1 с)

```mermaid
sequenceDiagram
  participant Mic as microphone()
  participant R as record.record
  participant T as _Tap
  participant Mi as Mind
  participant Ro as Room3D
  participant Li as Listener (Whisper)
  Mic->>R: блок int16
  R->>T: (итерация)
  T->>Mi: listen(блок), tick(t)
  Mi->>Ro: show(ep, t) — мир догоняет кадры, глаза → Vision, Pulse, Dreamer.see (раз в 1 с), Rerun, MuJoCo
  Mi->>Mi: doze.tire — давление сна; sleepy → doze (см. 6.6)
  Mi->>Mi: vitals раз в 2 с
  T->>Mi: miss(dt, голос?) — тоска, зов, похвала
  R->>Li: блок; на паузе фраза → Whisper → hear(слово)
```

Всё это идёт **в одном потоке**: микрофон, мир, Whisper, сохранение жизни и дневной сон.

### 6.3 Услышал слово

`Listener._phrase` → `transcribe` → `Mind.hear(word)`:
1. Время слова минус `align.LAG`, затем эпизод расписания.
2. `source.vec(ep)` — среднее зрения с начала эпизода или с маминого клика.
3. `Words.learn(said, x, steps)` под `life.lock`. Шагов меньше, когда тоска выше.
4. `life.save()` — **весь файл жизни, каждый раз** (ZEP-125), копии сдвигаются.
5. Узнал одно из 22 слов → `Speaker.say(w, звук мамы ± 0,15 с)`. Поток голоса: recall, 4 пробы, тракт, колонки.
   Пока он говорит, микрофон для Whisper молчит.
6. Мама заговорила через 0,2–2 с после повтора → `Voice.praise` (ZEP-127).

### 6.4 Клик (мамин взгляд)

Вкладка: `selection_change` → `picked` → `Room3D.point(name)`: глаза переводятся на предмет, признак эпизода
обнуляется. MuJoCo: двойной клик → `Game.show` видит `perturb.select` → тот же `point`.

### 6.5 Объятие

Выделен сам Maggot → `hug(True)` → `longing.held = True`. Тоска спадает с τ = 5 с, пока он выделен.
Конец сессии → `held = False`.

### 6.6 Сон посреди разговора (ZEP-134)

`doze.tire` на каждом такте: часы его дня = доля сессии × часы бодрствования по возрасту; нагрузка = слово, 1 − скука,
удивление сверх обычного. `Sleep.sleepy` (давление ≥ 0,7 и не плачет по маме) → `doze`:
«😴 уснул» → MuJoCo темнеет → `life.night(4, log=False)` (PCA образа дня, проигрывание слов) → 12 снов в окна
глаз по 0,25 с → `Sleep.nap()` → `life.save()` → «🌅 проснулся».

### 6.7 Конец сессии и ранний выход

```mermaid
sequenceDiagram
  participant Z as Zephyr
  participant M as main
  participant T as talk
  participant L as Life
  alt время вышло
    T->>T: record кончается → words.json, grounded.json (finally)
    T->>T: speaker.close() — договорить очередь
    T->>L: close_day(): day в журнал, night(12), save
  else Ctrl+C / закрыл вкладку
    M->>M: stop.set() → until() кончает поток блоков
    M->>M: idle.wait(60 с)
    T->>L: close_day() (из finally talk)
    M->>L: close_day() — второй вызов ничего не делает
  end
```

### 6.8 Следующий день

`Life.open` → последняя целая копия → `read` → новые шаги `migrations.STEPS` → `decode`. `birth` растит только
новые части. Для каждой части `grow(..., fresh=)` вызывает `fit`: та же форма — как есть, параметр вырос — Net2Net-нули,
стало меньше или класс пропал — `LifeError`, и запуск стоит. Возраст = `len(days) / 30.4` месяца.

### 6.9 Вехи на CI, Modal и Kaggle

`python -m runs.run runs/<веха>.json` → эксперимент → `runs.brains.brain(seed)` (свежий мозг сида, кэш joblib) →
`results/<веха>.json`, `runs/out/journal.csv`, MLflow. CI: `pytest` на каждом PR, `heavy` ночью, вручную или по метке.
Modal и Kaggle запускаются меткой `modal`/`kaggle`. Ответ приходит **только аннотацией** check-run
(`tools/kaggle_run.py _report`). Ненулевой код прогона даёт красный check (PR 144).

## 7. Развёртывание

| Где | Что | Как рисует |
|---|---|---|
| ПК Zephyr | живой режим, `data/mother/` | GPU (EGL/GLFW), окно MuJoCo, вкладка gradio |
| GitHub Actions | lint, pytest (кэш `runs/out/brains`), heavy, watchdog каждые 15 мин | llvmpipe |
| Modal | вехи на CPU, 16 ядер, официальные числа | llvmpipe |
| Kaggle | вехи на T4 | NVIDIA EGL (числа не бит-в-бит) |

## 8. Сквозные понятия: инвентарь состояния

Одна строка на каждый кусок состояния. «Кто пишет» и «когда» сняты с кода.

| Состояние | Где лежит | Кто пишет | Когда сохраняется | Кто читает | Тест |
|---|---|---|---|---|---|
| Файл жизни (все части) | `data/mother/life/life.npz` + `life.1…5.npz` | `Life._save` (encode → tmp → replace) | каждое слово, дневной сон, `close_day` | `Life.open`, `report` | test_life, test_life_migrate, test_live_saves |
| Журнал дней жизни | `life.days` внутри файла жизни | `Life.lived` в `close_day` | конец дня | `doze.months` (возраст), `report`, `Speaker.rng` | test_life (sessions_continue) |
| Запись сессии | `sNNN/session.json` + `voice.wav` | `record._write` (finally) | конец записи или выход | `journal`, веха 2.2 | test_mother (pipeline, early_exit) |
| Слова сессии | `sNNN/words.json`, `grounded.json` | `mother.live` (finally) | конец записи или выход | `journal`, веха 2.2 | test_mother (early_exit_keeps…) |
| Журнал речи и бюджет | `data/mother/journal.json` | только CLI `mother journal` | вручную | `check_budget` читает `session.json`, а не его | test_mother (budget) |
| Связка слов | `consciousness/words` (`vocab`, `E`, `memory` ≤ 64 пар) | `Mind.hear`, `night`, `doze` | с файлом жизни | `probs`, `report.known` | test_live, test_life_night, test_live_saves |
| Карта голоса | `consciousness/voice` (`poses`, `heard`, `best`, `praised`) | `Speaker._do`, `answered` | с файлом жизни (следующим словом или в конце дня) | `Speaker`, `report` | test_live_praise, test_live_saves, test_voice_repeat |
| Тоска | `subconscious/longing` | `Mind.miss`, `hug` | с файлом жизни | `Mind.hear` (шаги), `doze.sleepy`, панель | test_live (misses_mother, hug) |
| Давление сна | `subconscious/sleep` | `doze.tire`, `doze.doze` | с файлом жизни | `doze.sleepy`, панель | test_live_sleep |
| Кадры дня для снов | `subconscious/dreamer.day` (по 2×64×64×3 float32 в секунду) | `Room3D.show` | **с файлом жизни при каждом слове**, очищаются ночью | `Dreamer.night` | test_life_night |
| Образ снов | `subconscious/dreamer.pca`, `Z` | `Dreamer.night` | с файлом жизни | `doze` (сны), окно | test_life_night, test_live_sleep |
| Зрение и масштаб | `consciousness/vision`, `consciousness/scene` | `birth`, шаг переноса 1 | при рождении | `seeing` | test_live_saves (scene_keeps…), test_life |
| Родитель и почки | `parent`, `metacognition`, `subconscious`, `consciousness` | `birth` | при рождении | `Pulse` (копия parent) | test_life (birth_once) |
| Пульс | `Pulse.parent` (копия), `now` | `Pulse.see` | **не сохраняется** (по замыслу) | панель | test_live_pulse |
| Мозг сида при рождении | `runs/out/brains/` (joblib.Memory) | `runs.brains.brain` | при первом вызове на код | `birth`, все вехи | test_brains |
| Итоги вех | `results/*.json`, `runs/out/journal.csv`, `mlflow.db` | `runs.run` | конец прогона | docs/results.md, `mental_age` | test_runs |
| Итоги Modal и Kaggle | аннотации check-run, артефакты Actions | `tools/modal_run.py`, `tools/kaggle_run.py` | конец прогона | агент вручную | test для `_report` |
| Модели комнаты | `.cache/` (ToddlerBot, сканы, Poly Haven) | `fetch_room` | один раз | `Room` | test_room3d_* |
| Старые pickle | `words_head.pkl`, `voice_memory.pkl` | больше никто | — | `legacy` (только в первый день) | test_life (old_words_head_moves…) |

**Потоки и замки.** Мысль (микрофон, мир, Whisper, сон, запись) идёт в потоке `run` (во вкладке) или в главном
(в `--native`). Голос — в своём потоке `Speaker._work`. Окно MuJoCo — поток `launch_passive`. Gradio — главный поток.
Общий замок — `life.lock` (RLock): `Words.learn`, `Voice.babbled`/`best`/`praise`, `night`, `_save`.

## 9. Решения

Решения записаны в питчах `docs/pitches/` (world3d, life, months, birth, budding, permanence) и в DEVIATIONS.
Здесь только те, что держат живой режим:
одна жизнь вместо отращивания с утробы (life.md), три головы (19.12), MuJoCo (world3d), клик в Rerun во вкладке
(ZEP-114), отдельное окно MuJoCo (ZEP-126), похвала — любой голос мамы за 2 с (ZEP-127), слух по слогам (ZEP-130),
сон решает подсознание (ZEP-134).

## 10. Качество: сценарии проверки

| Цель | Сценарий | Чем проверено |
|---|---|---|
| Q1 | Ctrl+C посреди слова → слова дня, день и сессия на диске | test_live_saves, test_live (stop_midway), test_mother (early_exit) |
| Q1 | Правка кода, параметр вырос → тот же мозг | test_life_migrate |
| Q1 | Испорчен `life.npz` → берётся копия | test_life (backups) |
| Q2 | Поток голоса упал → строка «⚠️» в окне | `Speaker._work` (теста нет) |
| Q2 | Прогон Modal упал → красный check | PR 144 (tests tools) |
| Q3 | Ровно три головы | spec §3 и CLAUDE.md (автоматической проверки нет) |

## 11. Риски и технические долги (дыры)

Каждая дыра привязана к сценарию из §6. Найдены по коду, не по жалобам. Чинить начнём только после одобрения.

| # | Дыра простыми словами | Сценарий | Чем грозит |
|---|---|---|---|
| D1 (навыки в головах ✅ ZEP-140; такт — ZEP-141) | **Три головы в жизни лежат, но не работают.** Метакогниция и почки сознания и подсознания из почкования хранятся в файле и ни разу не вызываются в живом режиме. Навыки (слова, голос, сон, тоска) — отдельные объекты. Строку панели «Ведёт: сознание» пишет текст в коде, а не мозг. | 6.2, 6.3 | Главная идея «один мозг, три головы» в живом режиме пока не настоящая |
| D2 | **Вехи проверяют не того Maggot.** Все вехи берут свежий мозг сида из кэша, а не жизнь Zephyr. Веха 2.2 учит слова на 2D-сценах, хотя он говорил над 3D-комнатой. | 6.9 | Вехи пройдены или провалены про «брата-близнеца», а не про живого |
| D3 ✅ ZEP-138 | **Кадры снов пишутся в файл жизни на каждом слове.** Кадр в секунду, около 100 КБ каждый, за 20 мин ~120 МБ. Весь этот объём пишется при каждом слове, и 5 копий сдвигаются. | 6.3 | Запись тормозит, файл раздувается, микрофон ждёт |
| D4 ✅ ZEP-137 | **Всё в одном потоке с микрофоном**: Whisper, запись жизни, дневной сон (снам ~3 с плюс PCA). Переполнение `sounddevice` никто не проверяет (`stream.read` отдаёт флаг, он выбрасывается). | 6.2, 6.6 | Звук мамы во время сна или долгой записи пропадает молча; часы сессии отстают |
| D5 ✅ ZEP-138 | **5 копий жизни сменяются за 5 слов.** Копии — это последние 5 сохранений, а не последние дни. Проверки на nan перед записью нет. | 6.3, 6.8 | Испорченный мозг (как было с nan в ZEP-125) за минуту затирает все копии |
| D6 ✅ ZEP-139 | **Сны помнят только кусок дня.** Дневной сон учит образ на кадрах с прошлого сна и стирает их, ночь — на кадрах после последнего дневного сна. Прошлые образы заменяются, а не копятся. | 6.6, 6.7 | Сны — только о последних минутах, не о жизни |
| D7 ✅ ZEP-139 | **Два журнала дней.** `life.days` (возраст, сон) и `journal.json` с `session.json` (бюджет 61 ч) ведутся отдельно, `journal.json` обновляется только вручную. Возраст = сессии / 30,4: сессия на 1 минуту = день жизни. | 6.7, 6.8 | Возраст и бюджет могут разойтись; короткие пробные запуски старят его |
| D8 ✅ ZEP-137 | **Окно MuJoCo и мир — гонка потоков.** Мир шагает (`room.step`) в потоке разговора без замка окна, а окно рисует те же данные в своём потоке. По документации MuJoCo менять `data` можно только под `viewer.lock()`. | 6.2, 6.4 | Редкие падения или мусор в окне |
| D9 ✅ ZEP-139 | **Связка слов помнит только 64 последних пары**, и отчёт «чему научился» считает только по ним. | 6.3, отчёт | Отчёт врёт: старые слова пропадают из панели, хотя в весах остались |
| D10 ✅ ZEP-139 | **`--flat` и 3D пишут в одну связку слов** с зрением, выученным в 3D-комнате. | 6.3 | Слова, выученные в 2D, портят 3D и наоборот |
| D11 ✅ ZEP-138 | **Ранний выход: ночь может пройти раньше, чем разговор договорит.** `main` ждёт 60 с, потом сам вызывает `close_day`. Если Whisper ещё дописывает, слова после ночи попадут в уже закрытый день. | 6.7 | Последние слова и повторы не в своём дне |
| D12 | **Итоги Modal и Kaggle не возвращаются в репозиторий сами.** Видны только в аннотации, `results/*.json` переносит агент руками. 2.9 (FAIL, 20.12) так и не записан в `results/`. | 6.9 | Итог вехи теряется или записывается с опозданием |
| D13 ✅ ZEP-139 | **Карта голоса растёт без конца** (`poses`/`heard` при каждом повторе), recall перебирает всё. | 6.3 | Повтор со временем медленнее, файл больше |
| D14 ✅ ZEP-137, ZEP-138 | **Шум при Ctrl+C** («Exception in thread»): потоки-демоны умирают посреди работы. | 6.7 | Пугает, а настоящий сбой в этом шуме не виден (Q2) |

Сводная картина: дыры D1 и D2 — **про смысл** (тот ли мозг живёт и тот ли проверяется), D3–D6 и D11 —
**про сохранность** (Q1), D4, D12 и D14 — **про молчаливые сбои** (Q2), остальные — про точность и скорость.

## 12. Словарь

| Слово | Смысл |
|---|---|
| Жизнь | файл `life.npz`: весь мозг одного Maggot |
| Часть | кусок мозга в жизни по имени (`consciousness/words`) |
| День | одна живая сессия |
| Ночь | `Life.night`: образ дня в снах + проигрывание слов |
| Дневной сон | `doze`: та же ночь, короче, посреди сессии |
| Пульс | копия родителя, которая только смотрит: удивление, любопытство, скука |
| Веха | проверка умения с замороженным порогом на сидах 1001–1003 |
| Свежий сид | мозг при рождении из кэша `runs.brains`, без прожитых дней |
| Net2Net | расширение параметра нулями: функция та же, новые нейроны молчат |
