"""Белый список vulture (мёртвый код): python -m vulture (см. pyproject.toml).

Две части. «API библиотек» — имена, которые зовёт не наш код (Gymnasium, Pymunk,
dataclass), это не долг. «Известные долги» — дыры из аудита 18.12 со ссылкой на
задачу Linear: закрывая задачу, убери её строки. Новое имя сюда — только вместе с задачей.
"""

# ruff: noqa
_ = None

# ---------- API библиотек: не долг ----------
_.friction  # pymunk.Shape.friction (worlds/prenatal/physics2d.py, worlds/scenes.py)
metadata  # gymnasium.Env.metadata (worlds/prenatal/womb_env.py)
_.action_space  # gymnasium.Env (worlds/prenatal/womb_env.py)
_.observation_space  # gymnasium.Env (worlds/prenatal/womb_env.py)
_.on_log  # transformers.TrainerCallback (saltic_coder/train.py, ZEP-151)
options  # gymnasium.Env.reset(seed, options) (worlds/prenatal/womb_env.py)
_.render  # gymnasium.Env.render (worlds/prenatal/womb_env.py)
_.damping  # pymunk.Space.damping: читает Pymunk (worlds/postnatal/mobile.py)
_.solref  # MjsGeom.solref: читает компилятор MuJoCo (worlds/room3d/room.py, скан)
_.conaffinity  # MjSpec.conaffinity: читает компилятор MuJoCo (worlds/room3d/body.py, hand.py)
_.forcerange  # MjSpec.forcerange: читает компилятор MuJoCo (worlds/room3d/body.py, hand.py)
_.limited  # MjSpec.limited: предел длины сухожилия (worlds/room3d/ribbon.py)
_.forcelimited  # MjSpec.forcelimited: читает компилятор MuJoCo (worlds/room3d/body.py, hand.py)
_.ctrlrange  # MjSpec.ctrlrange: читает компилятор MuJoCo (worlds/room3d/body.py, hand.py)
_.targetbody  # MjSpec.targetbody: читает компилятор MuJoCo (worlds/room3d/body.py, hand.py)
_.fovy  # MjSpec.fovy: читает компилятор MuJoCo (worlds/room3d/body.py, hand.py)
_.userdata  # MjsHField.userdata: читает компилятор MuJoCo (worlds/room3d/room.py, пруд)
_.elevation  # MjvCamera.elevation: читает рендер MuJoCo (tests/worlds/test_room3d_meadow.py)
_.azimuth  # MjvCamera.azimuth: читает рендер MuJoCo (там же)
_.distance  # MjvCamera.distance: читает рендер MuJoCo (там же)
_.MAX_IMAGE_PIXELS  # PIL.Image.MAX_IMAGE_PIXELS: читает Pillow (worlds/room3d/meadow.py, панорама 8K)
_glade  # autouse-фикстура pytest: зовёт pytest (tests/worlds/conftest.py)
_quiet  # autouse-фикстура pytest: зовёт pytest (tests/runs/test_live_alarm.py)
source  # поле dataclass Step: ссылка на источник ступени (milestones/mental_age.py)

_.__new__  # конструктор подкласса ndarray: зовёт Python (worlds/prenatal/womb.py, клип с телом)

# ---------- Известные долги ----------
