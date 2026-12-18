"""Белый список vulture (мёртвый код): python -m vulture (см. pyproject.toml).

Две части. «API библиотек» — имена, которые зовёт не наш код (Gymnasium, Pymunk,
dataclass), это не долг. «Известные долги» — дыры из аудита 18.12 со ссылкой на
задачу Linear: закрывая задачу, убери её строки. Новое имя сюда — только вместе с задачей.
"""
# ruff: noqa
_ = None

# ---------- API библиотек: не долг ----------
_.friction            # pymunk.Shape.friction (worlds/physics2d.py, milestones/stimuli.py)
metadata              # gymnasium.Env.metadata (worlds/womb_env.py)
_.action_space        # gymnasium.Env (worlds/womb_env.py)
_.observation_space   # gymnasium.Env (worlds/womb_env.py)
options               # gymnasium.Env.reset(seed, options) (worlds/womb_env.py)
_.render              # gymnasium.Env.render (worlds/womb_env.py)
source                # поле dataclass Step: ссылка на источник ступени (milestones/mental_age.py)

# ---------- Известные долги ----------
run_over_seeds        # ZEP-39: дубль milestones/suite.run, удалить (milestones/seeds.py)
rep                   # ZEP-39: лишняя переменная в тесте (tests/test_seeking.py)
possible              # ZEP-39: лишняя переменная в тесте (tests/test_seeking.py)
params                # ZEP-38: RunConfig.params читает только PR 19 (каналы); дальше — все эксперименты runs
out_dir               # ZEP-38: run._organism не пишет в out_dir, а портит и восстанавливает results/
lab                   # ZEP-38: experiments/ultrasound.py уйдёт в runs
