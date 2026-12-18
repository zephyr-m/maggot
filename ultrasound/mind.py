"""Зонды ума для УЗИ (ZEP-45): любопытство, рабочая память, ожидание удара сердца.

Как и остальные зонды, срез только смотрит: всё идёт через Parent.frozen(), влечение
SEEKING на срезе свежее, с τ этой недели (до рождения своего влечения у родительской метакогниции нет).
Ориентир — обычный плод и младенец:

  * любопытство (SEEKING): привыкание и восстановление к новому (habituation /
    dishabituation, Leader et al. 1982 — на повтор стимула плод отвечает всё слабее,
    на новый снова сильно; у младенцев Fantz 1964). Родительская метакогниция видит подряд возможные
    события утробы, потом новое — невозможное событие или его возможная пара.
    Привыкание — ценность на последнем знакомом клипе / на первом (↓, его даёт
    счётный бонус 1/n в самом SEEKING, это зашито); восстановление — ценность
    на кадрах невозможного события / на кадрах его возможной пары (↑, его даёт
    только выученное ожидание родительской метакогниции);
  * рабочая память (parent/mind/, такт ZEP-27): объём — сколько слотов из трёх занято
    в среднем на такте утробы (Cowan 2001: у младенца мало); удержание — сколько
    тактов фокус держится после события, если дальше нет входа (отсроченный ответ,
    Diamond 1985), на невозможном событии и на возможном;
  * ожидание удара сердца: родительская метакогниция на каждом кадре ждёт телесный вход следующего,
    в том числе сердце матери (worlds/prenatal/heartbeat.py). Мастерство (skill) —
    1 − MSE ожидания сердца / MSE «будет как сейчас» (persistence): > 0 — ждёт удар
    лучше, чем ничего не ждать.
"""

import copy

import numpy as np

from parent.mind.cycle import Cycle
from parent.mind.workspace import SLOTS
from parent.parent import CONTEXT
from parent.seeking import Seeking
from worlds.prenatal import womb

EVENTS = womb.SOURCES.index("events")  # регион событий: в нём SEEKING меряет любопытство
HEART = -1  # сердце — последний телесный канал (womb.N_SENSE: dx, dy, опора, сердце)


def heart_clips(seed, n=20):
    """Спокойные клипы утробы (дрейф) с сердцем матери на каждом кадре. Свои сиды."""
    return womb.womb_clips(
        80_000 + seed,
        n_env=0,
        n_events=0,
        n_drift=n,
        n_waves=0,
        channels=("waves", "rhythm"),
        body_dropout=0.0,
    )


def _value(parent, clip, frames=None):
    """Прожить клип; средняя ценность SEEKING на кадрах frames (по умолчанию на всех)."""
    parent.reset()
    parent.region = EVENTS
    for f, b in zip(clip, womb.body_of(clip), strict=True):
        parent.step(f, b)
    vals = parent.values  # ценность есть с кадра CONTEXT: кадр i — vals[i - CONTEXT]
    pick = vals if frames is None else [vals[i - CONTEXT] for i in frames]
    return float(np.mean([v["value"] for v in pick]))


def curiosity(parent, voe, tau, n_familiar=6):
    """Любопытство SEEKING: {"habituation": ↓, "dishabituation": ↑} по испытаниям.

    Испытание: свежее влечение, n_familiar возможных событий подряд (привыкание),
    потом с одной и той же копии влечения — возможная пара и невозможное событие."""
    hab, dis = [], []
    with parent.frozen():
        for i in range(0, len(voe) - n_familiar, n_familiar + 1):
            parent.seeking = Seeking(tau)
            fam = [_value(parent, a) for a, _, _ in voe[i : i + n_familiar]]
            a, b, ev = voe[i + n_familiar]
            used = copy.deepcopy(parent.seeking)
            pos = _value(parent, a, (ev, ev + 1))
            parent.seeking = used
            imp = _value(parent, b, (ev, ev + 1))
            hab.append(fam[-1] / (fam[0] + 1e-12))
            dis.append(imp / (pos + 1e-12))
    return {"habituation": float(np.mean(hab)), "dishabituation": float(np.mean(dis))}


def _hold(cycle, clip, ev):
    """Прожить клип до конца события; сколько тактов без входа фокус потом держится."""
    cycle.live(clip[: ev + 2], region=EVENTS)
    ws, n = cycle.workspace, 0
    while ws.slots["focus"] is not None:
        ws.tick()
        n += 1
    return n


def memory(parent, heldout, voe, tau):
    """Рабочая память такта: {"span": занято слотов из 3, "hold": тактов после невозможного,
    "hold_possible": после возможного}. Статистика внимания копится на отложенной утробе."""
    with parent.frozen():
        parent.seeking = Seeking(tau)
        warm = Cycle(parent)
        filled = []
        for c in heldout:
            for slots, _ in warm.live(c):
                filled.append(sum(slots[k] is not None for k in SLOTS))
        hold = {"hold": [], "hold_possible": []}
        for a, b, ev in voe:
            for key, clip in (("hold_possible", a), ("hold", b)):
                parent.seeking = copy.deepcopy(warm.parent.seeking)
                cycle = Cycle(parent)
                cycle.salience = copy.deepcopy(warm.salience)
                hold[key].append(_hold(cycle, clip, ev))
    return {"span": float(np.mean(filled)), **{k: float(np.mean(v)) for k, v in hold.items()}}


def heart(parent, clips):
    """Ожидание удара сердца: {"skill": 1 − MSE ожидания / MSE persistence, "err": MSE}."""
    own, last = [], []
    with parent.frozen():
        for c in clips:
            parent.reset()
            body = womb.body_of(c)
            for t, (f, b) in enumerate(zip(c, body, strict=True)):
                if t > 0:
                    own.append(parent.expect_body(b[: womb.N_CMD])[HEART] - b[HEART])
                    last.append(body[t - 1, HEART] - b[HEART])
                parent.step(f, b)
    err = float(np.mean(np.square(own)))
    return {"skill": 1.0 - err / float(np.mean(np.square(last))), "err": err}
