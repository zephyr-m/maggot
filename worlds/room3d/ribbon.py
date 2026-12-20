"""Мобиль и лента на ручке (ZEP-105, веха 2.5 на руках, питч world3d шаг 3).

Ориентир — опыт Rovee-Collier (1969) в варианте с ручкой (Watanabe & Taga 2006, младенцы 2–3 мес):
игрушка висит на нити над коленями, правое запястье привязано к ней лентой. Рывок ручки тянет
ленту и качает игрушку; лента снята — ручка мобиль не трогает. Награды нет: мир только отвечает.

Готовое: нить и лента — пространственные сухожилия MuJoCo (spatial tendon) с пределом длины:
натянутое не длиннее предела, провисшее не мешает. Лента привязывается на месте с провисом
SLACK: дрожь ручки не доходит, взмах — дёргает игрушку. Снятая лента — без предела.
Качание гаснет за доли секунды (AIR): фигурка мобиля лёгкая, воздух и трение подвеса.
"""

import numpy as np

PIVOT = (0.05, 0.4, 0.66)  # точка подвеса над ногами сидящего ToddlerBot, вне досягаемости ручки, м
STRING = 0.25  # длина нити, м: игрушка висит перед глазами (голова ≈ 0,31 м)
SLACK = 0.01  # провис ленты при привязке, м
HAND = "right_кисть"  # лента на правой ручке
AIR = 0.05  # доля скорости игрушки, что остаётся за секунду (воздух и трение подвеса)


def hang(pivot=PIVOT):
    """Где висит игрушка в покое: под точкой подвеса pivot на длину нити."""
    return pivot[0], pivot[1], pivot[2] - STRING


def add(spec, toy, prefix, pivot=PIVOT):
    """Нить от подвеса к игрушке (тело toy) и лента от запястья к ней (пока не привязана)."""
    spec.worldbody.add_site(name="подвес", pos=list(pivot))
    spec.body(toy).add_site(name="игрушка")
    spec.body(f"{prefix}{HAND}").add_site(name="запястье")
    for name, a, rgba in (("нить", "подвес", [0.9, 0.9, 0.9, 1]), ("лента", "запястье", [0.9, 0.2, 0.3, 1])):
        t = spec.add_tendon(name=name, range=[0, STRING], width=0.002, rgba=rgba)
        t.limited = name == "нить"
        t.wrap_site(a)
        t.wrap_site("игрушка")


def air(model, body):
    """Качание гаснет: вязкое трение свободного сустава игрушки (тело body)."""
    v = model.jnt_dofadr[model.body_jntadr[body]]
    model.dof_damping[v : v + 6] = -np.log(AIR) * model.body_subtreemass[body]


def tie(model, data, on):
    """Привязать ленту (on) на месте с провисом или снять её."""
    t = model.tendon("лента").id
    model.tendon_range[t] = 0.0, data.ten_length[t] + SLACK
    model.tendon_limited[t] = on
