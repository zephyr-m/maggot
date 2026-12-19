"""Кисть с четырьмя пальцами (ZEP-99, решение Zephyr 19.12): своя, по размеру руки ToddlerBot.

У ToddlerBot пальцев нет (захват-губки или ладонь), поэтому кисть своя: ладонь, три пальца и
большой палец напротив; в пальце три фаланги, в большом — две. Как у младенца первых месяцев,
пальцы сжимаются вместе (синергия, ладонный хват; Halverson 1931, Twitchell 1965): одна тяга
«сжать» — фиксированный тендон по всем суставам пальцев — и одно позиционное управление;
пальцы по отдельности — свой привод у каждого (момент на тендон пальца), по умолчанию 0:
этому он учится позже сам (рост параметров, не новая голова). Пружина суставов
раскрывает пальцы, когда тяга отпущена.

Кисть строится в системе запястья ToddlerBot: предплечье идёт вдоль −z, ладонь — к +y.
Размеры: ладонь ≈ 5×4,4 см, палец ≈ 3,7 см — как у руки робота ростом 56 см.
"""

import mujoco

PALM = (0.022, 0.0075, 0.025)  # полуразмеры ладони (x — ширина, y — толщина, z — длина), м
PHALANX = (0.015, 0.012, 0.01)  # длины фаланг пальца, м
THUMB = (0.014, 0.012)  # длины фаланг большого пальца, м
RADIUS = 0.0055  # толщина фаланги, м
FINGERS = (-0.0145, 0.0, 0.0145)  # смещение пальцев по ширине ладони, м
CURL = 1.6  # предел сгиба сустава, рад
SPRING = 0.004  # жёсткость, раскрывающая пальцы, Н·м/рад
ARMATURE = 5e-5  # инерция привода сустава: устойчивость лёгких фаланг на шаге 2 мс
GRIP_KP = 0.6  # сила тяги «сжать» (позиционное управление тендоном)
GRIP_FORCE = 3.0  # предел тяги, Н·м
ALONE = 0.02  # предел момента пальца по отдельности, Н·м (пока 0: учится позже сам)
GRIP_RANGE = (0.0, CURL * 11)  # тендон = сумма 11 сгибов: 0 — раскрыта, максимум — кулак


def _phalanges(prefix, lengths, axis):
    """Цепочка фаланг вдоль −z: каждая — капсула с шарниром сгиба."""
    out, tail = "", ""
    for k, length in enumerate(lengths):
        out += (
            f'<body name="{prefix}{k}" pos="0 0 {0 if k == 0 else -lengths[k - 1]:.4f}">'
            f'<joint name="{prefix}{k}" axis="{axis}" range="0 {CURL}" stiffness="{SPRING}" damping="0.002" armature="{ARMATURE}"/>'
            f'<geom type="capsule" fromto="0 0 0 0 0 {-length:.4f}" size="{RADIUS}" class="палец"/>'
        )
        tail += "</body>"
    return out + tail


def xml(side):
    """MJCF кисти: тело «кисть» (side: left/right); тягу «сжать» добавляет grip."""
    sign = 1 if side == "left" else -1
    px, py, pz = PALM
    bodies = ""
    for i, x in enumerate(FINGERS):
        b = _phalanges(f"палец{i}_", PHALANX, f"{sign} 0 0")
        bodies += f'<body name="палец{i}" pos="{x:.4f} 0 {-2 * pz:.4f}">{b}</body>'
    b = _phalanges("большой_", THUMB, f"0 {sign} 0")
    bodies += f'<body name="большой" pos="{sign * px:.4f} {py:.4f} {-pz:.4f}" euler="0 {-sign * 0.9:.3f} 0">{b}</body>'
    return f"""<mujoco model="кисть">
  <default><default class="палец"><geom rgba="0.93 0.78 0.66 1" contype="2" conaffinity="1" condim="4"
    friction="1.2 0.01 0.001" density="1100"/></default></default>
  <worldbody>
    <body name="кисть">
      <geom name="ладонь" type="box" pos="0 0 {-pz:.4f}" size="{px} {py} {pz}" class="палец"/>
      {bodies}
    </body>
  </worldbody>
</mujoco>"""


def joints():
    """Суставы пальцев кисти (без префикса), по которым идёт тяга «сжать»."""
    fingers = [f"палец{i}_{k}" for i in range(len(FINGERS)) for k in range(len(PHALANX))]
    return fingers + [f"большой_{k}" for k in range(len(THUMB))]


def grip(spec, prefix):
    """Синергия «сжать» кисти с префиксом: тендон по всем суставам пальцев и одно позиционное управление."""
    tendon = spec.add_tendon(name=f"{prefix}сжать")
    for j in joints():
        tendon.wrap_joint(f"{prefix}{j}", 1.0)
    act = spec.add_actuator(
        name=f"{prefix}сжать", target=f"{prefix}сжать", trntype=mujoco.mjtTrn.mjTRN_TENDON
    )
    act.set_to_position(kp=GRIP_KP)
    act.ctrlrange = GRIP_RANGE
    act.forcelimited = True
    act.forcerange = [0.0, GRIP_FORCE]  # тяга только сжимает; раскрывает пружина, без рывка
    for name, count in [(f"палец{i}", len(PHALANX)) for i in range(len(FINGERS))] + [("большой", len(THUMB))]:
        own = spec.add_tendon(name=f"{prefix}{name}")
        for k in range(count):
            own.wrap_joint(f"{prefix}{name}_{k}", 1.0)
        alone = spec.add_actuator(
            name=f"{prefix}{name}", target=f"{prefix}{name}", trntype=mujoco.mjtTrn.mjTRN_TENDON
        )
        alone.ctrlrange = [-ALONE, ALONE]  # по отдельности: момент, по умолчанию 0 — учится сам
    return act


def spec(side):
    """Кисть как MjSpec для прикрепления к запястью."""
    return mujoco.MjSpec.from_string(xml(side))
