"""Такт первой головы: восприятие → оценка → запись (ZEP-27, спека §17).

Один ход, через который проходят все участники (Standard Model of the Mind,
Laird, Lebiere & Rosenbloom 2017: цикл ~50 мс, модули говорят только через буферы):
  0. до кадра — голова оценивает уверенность p в следующем кадре (head.features),
     правила называют ожидаемый исход и вес его автора (RuleBook.predict, ZEP-24);
  1. восприятие — ствол получает кадр, телесный вход и что почувствовал спинной мозг
     (FELT, ZEP-44); сам же считает ошибку ожидания и сигналы ценности в своём регионе:
     SEEKING и валентность «больно» (Trunk.step, ZEP-36);
  2. оценка — правила сверяются с исходом, ожидание ствола идёт мнением автора «сам»,
     новый исход мира пишется правилом «физика» (rules.meet); потенциал внимания из
     удивления, неуверенности головы и ценности решает, достоин ли кадр фокуса
     (Salience, ZEP-28);
  3. запись — кандидаты соревнуются за слоты рабочей памяти (workspace.py):
     ситуация (r_t, регион, удивление, p, правило, что почувствовал), фокус (допущенный регион),
     цель (регион с наибольшим прогрессом SEEKING); победители видны всем, слоты стареют.

Спинной мозг в такт не входит, он ниже (§15): рефлекс уже сработал в теле, такт видит
журнал дуги с задержкой. Порядок на толчок: такт t0 — рефлекс, t0+1 — «больно» (валентность
в ценности), t0+2 — событие гнезда диалога (будущего сознания); запустить рефлекс такт не может.

Чего в такте нет: выбора действия (только после рождения, §5) и обучения медленных
весов (ствол учится так, как его включили: днём только быстрая память, см. Trunk.step).
Кадры без полного контекста (t < CONTEXT) воспринимаются, но не оцениваются:
τ, голова и SEEKING определены только на кадрах с полным контекстом.

Регион — игра, в которой меряется прогресс и живут правила: её называет выбор игры
(GameChoice, ZEP-28) по ситуации клипа, без него — источник утробы (clip.source).
Сон правил (RuleBook.sleep) в такт не входит: это медленный темп (§6).
"""

import math

import numpy as np

from spine.reflex import FELT
from trunk.head import features
from trunk.mind.rules import glance, meet
from trunk.mind.salience import Salience, situation
from trunk.mind.workspace import Workspace
from trunk.trunk import CONTEXT
from worlds.prenatal.womb import BODY_DIM, N_CMD, body_of, felt_of, source_of


class Cycle:
    def __init__(self, trunk, head=None, games=None, book=None, workspace=None):
        """trunk — ствол с влечением (gestation.born); head — первая голова (ConfidenceHead)
        или None, пока её нет; games — выбор игры (GameChoice) или None: регион = источник;
        book — правила (rules.calibrate) или None, пока их нет."""
        if trunk.seeking is None:
            raise ValueError("у ствола нет влечения SEEKING: ствол берётся при рождении (born)")
        self.trunk, self.head, self.games, self.book = trunk, head, games, book
        self.salience = Salience(trunk.seeking.tau)
        self.workspace = Workspace() if workspace is None else workspace
        self.errs, self.n = [], 0  # n — тактов прожито: время рождения правил

    def reset(self):
        """Новый клип: контекст ствола и ошибки сброшены; рабочая память и статистика
        внимания живут дальше (цель и фокус переживают смену сцены)."""
        self.trunk.reset()
        self.errs = []

    def tick(self, frame, body=None, region=None, felt=None):
        """Один такт; region=None — регион ствола остаётся прежним; felt — FELT спинного мозга.
        Возвращает (что в слотах после записи, сигналы такта или None без контекста)."""
        t, ws = self.trunk, self.workspace
        if region is not None:
            t.region = region
        body = np.zeros(BODY_DIM) if body is None else np.asarray(body, float)
        full = len(t.rs) >= CONTEXT
        p = rule = None
        if full:  # 0. до кадра: уверенность головы и ожидание правил
            if self.head is not None:
                p = float(self.head.prob(features(t, body[:N_CMD], self.errs, self.head.value)[None])[0])
            if self.book is not None:
                r_t, pending = t.rs[-1], glance(t, body[:N_CMD])
                rule = self.book.predict(*pending[:2], t.region)
        err = t.step(frame, body, felt)  # 1. восприятие (+ ценность в стволе)
        self.errs.append(err)
        self.n += 1
        signals = None
        if full:  # 2. оценка
            value = t.values[-1]
            signals = {**value, **self.salience.observe(err, p, value["value"]), "confidence": p}
            if self.book is not None:
                signals["rule_hits"] = meet(self.book, *pending, t.rs[-1] - r_t, t.region, self.n)
        surprise = None if signals is None else signals["surprise"]
        seen = {"r": t.rs[-1].copy(), "region": t.region, "surprise": surprise, "confidence": p}
        seen["rule"] = None if rule is None else {"index": rule[2], "weight": rule[1]}
        seen["felt"] = dict(zip(FELT, t.felts[-1].tolist(), strict=True))
        ws.offer("situation", seen, math.inf, "trunk")  # 3. запись: восприятие всегда новое
        if signals is not None:
            if signals["admit"]:
                ws.offer("focus", t.region, signals["potential"], "salience")
            goal = t.seeking.interest()
            if goal is not None and t.seeking.lp[goal] > 0:
                ws.offer("goal", goal, t.seeking.lp[goal], "seeking")
        out = ws.broadcast()
        ws.tick()
        return out, signals

    def region_of(self, clip):
        """Игра клипа: выбор игры по ситуации клипа (ствол только смотрит), иначе источник."""
        return source_of(clip) if self.games is None else self.games.choose(situation(self.trunk, clip))

    def live(self, clip, region=None):
        """Прожить клип такт за тактом с начала; телесный вход из clip.body.
        region=None — регион называет region_of(clip)."""
        region = self.region_of(clip) if region is None else region
        self.reset()
        return [
            self.tick(f, b, region, s) for f, b, s in zip(clip, body_of(clip), felt_of(clip), strict=True)
        ]
