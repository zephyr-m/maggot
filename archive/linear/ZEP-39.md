# ZEP-39: Аудит: архив v0–v4 и мёртвый код

- Статус: Done
- Веха: Стадия 0 — инфраструктура
- Создана: 2026-12-18T05:48:18.847Z
- Закрыта: 2026-12-18T09:17:33.083Z
- Приоритет: Low
- Связь (related, outbound): ZEP-24 Правила с автором в родительской метакогниции: мост родительская метакогниция → запись
- Ссылка: https://github.com/zephyr-m/maggot/pull/37 — PR 37

Старые эксперименты и неиспользуемые функции лежат рядом с живым кодом.

* `experiments/trunk_v0.py`, `trunk_v1_forgetting.py`, `trunk_v2_keys.py`, `bench_splitmnist.py`, `organism.py`, `report.py`: архив ночи 17.12. В v1 и v2 одни и те же MLP и EWC скопированы. Слой правил и авторов (спека §3–4) живёт только в `organism.py`, в стволе его нет (ZEP-24).
* `milestones/seeds.py::run_over_seeds` никто не зовёт, его дублирует `milestones/suite.run`.
* `milestones/seeds.py::summarize` зовёт только архивный v0.

Цель: архив в `experiments/archive/` с пометкой «заморожено», мёртвые функции удалить, `suite` и `seeds` слить в одно.
