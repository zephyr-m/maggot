"""Веха 2.7 «тянуться и брать» (ZEP-101, питч world3d шаг 5, Г4): python -m runs.run runs/reach.json.

Как у младенца (von Hofsten 1979, 1991): тянется к тому, на что смотрит, с рождения, а берёт
к 4–5 мес. ToddlerBot сидит, перед правой ручкой на нити висит игрушка (подвес PIVOT). Глаза
сведены на неё: цель взмаха — точка схождения взгляда (вергенция). Каждый день — BURSTS взмахов:
сознание (heads.consciousness.Reach, лепет к цели) даёт команду плечу и локтю, рука летит,
и где она оказалась, учит обратную модель «куда идёт моя рука» (тянуться учатся и в темноте, по
ощущению своей руки, Clifton 1993). Ладонь коснулась игрушки — пальцы сжимает хватательный рефлекс
(spine.reflex.Grasp, решение Zephyr 20.12). Захват — игрушка в сжатой ладони в конце взмаха.
Спаренный (yoked control): тот же лепет и рефлекс, но учится по чужим ощущениям — где была рука
привязанного (своя команда не объясняет то, что он чувствует). Награды нет.
2.7′ (ZEP-111, runs/reach_prime.json): то же без забывания в обратной модели — в 2.7 на 1002–1003
хват падал в дни 7–8 от раскачки ковариации RLS (covariance windup).
"""

import numpy as np

from heads.consciousness import REACH_FORGET, REACH_FORGET_PRIME, Reach
from milestones import thresholds as T
from milestones.stage2 import m2_7_reach as m27
from runs.experiments import agency
from spine.reflex import Grasp
from worlds.room3d.room import Room

TOY = "птичка"  # лёгкая фигурка (≈90 г), как в 2.5 на руках
PIVOT = (0.16, 0.2, 0.42)  # подвес перед правой ручкой сидящего ToddlerBot, м: игрушка на ≈0,17 м
ARM = ("right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw_drive", "right_elbow_roll")
GRIP = "right_сжать"  # синергия пальцев правой кисти
HAND = ("right_кисть", "right_палец", "right_большой")  # куски ладони и пальцев
FLIGHT = 15  # кадров (0,75 с) полёта руки: где она тут — то, что почувствовал
REACH = 30  # кадров взмаха
BACK = 15  # кадров возврата к покою
HELD = 5  # кадров касания сжатой ладонью в последних 10 кадрах взмаха — захват


def _index(room, names):
    motors = [room.model.actuator(a).name for a in room.motors]
    return [motors.index(f"{room.prefix}{n}") for n in names]


def session(seed, yoked=None, forget=REACH_FORGET):
    """Дни взмахов: доля захватов по дням и где была рука после каждого взмаха.

    yoked — что чувствовал привязанный (рука после его взмахов): спаренный учится по ним."""
    rng = np.random.default_rng(seed)
    room = Room([TOY], seed=seed, real=False, pond=None, glade=False, mobile=True, pivot=PIVOT)
    arm, (grip,) = _index(room, ARM), _index(room, [GRIP])
    hand = room.model.body(f"{room.prefix}{HAND[0]}").id
    close = room.model.actuator_ctrlrange[room.motors[grip], 1]
    rest = room.data.ctrl[room.motors].copy()
    reach, reflex, felt, share = Reach(len(arm), forget=forget), Grasp(close), [], []
    for day in range(T.REACH_DAYS):
        held_today = 0
        for _ in range(T.REACH_BURSTS):
            room.look(room.where(TOY))
            goal = room.gaze()[2]  # куда сведены глаза
            command = reach.aim(goal, rng, day)
            target = rest.copy()
            target[arm] += command
            held, sensed = 0, None
            for f in range(REACH + BACK):
                if f == REACH:
                    target = rest.copy()
                touched = any(p.startswith(f"{room.prefix}{h}") for p in room.touching(TOY) for h in HAND)
                target[grip] = reflex(touched, 0.0)
                room.act(target)
                room.step()
                room.look(room.where(TOY))
                if f == FLIGHT:
                    sensed = room.data.xpos[hand].copy()
                held += REACH - 10 <= f < REACH and touched and reflex.holding
            held_today += held >= HELD
            felt.append(sensed)
            reach.learn(sensed if yoked is None else yoked[len(felt) - 1], command)
        share.append(held_today / T.REACH_BURSTS)
    room.close()
    return share, felt


def reach(seed):
    """Веха 2.7 на одном сиде: привязанный младенец и спаренный с ним."""
    tied, felt = session(seed * 100 + 70)
    yoked, _ = session(seed * 100 + 71, yoked=felt)
    return m27.check(tied, yoked)


def reach_prime(seed):
    """Веха 2.7′ на одном сиде: то же без забывания (ZEP-111)."""
    tied, felt = session(seed * 100 + 70, forget=REACH_FORGET_PRIME)
    yoked, _ = session(seed * 100 + 71, yoked=felt, forget=REACH_FORGET_PRIME)
    return m27.check(tied, yoked, m27.NAME_PRIME)


def run_prime(cfg, ck, log_path):
    """Веха 2.7′ по сидам (ZEP-111)."""
    return agency.run(cfg, ck, log_path, reach_prime, "2.7′", "grasp_share")


def run(cfg, ck, log_path):
    """Веха 2.7 по сидам: отчёт как у 2.5 (agency.run), доля захватов по дням."""
    return agency.run(cfg, ck, log_path, reach, "2.7", "grasp_share")
