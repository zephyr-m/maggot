"""Такт первой головы: восприятие → оценка → запись (ZEP-27, спека §17).

Один ход, через который проходят все участники (Standard Model of the Mind,
Laird, Lebiere & Rosenbloom 2017: цикл ~50 мс, модули говорят только через буферы):
  0. до кадра — головы через порт before (heads/, ZEP-63): метакогниция оценивает
     уверенность p в следующем кадре, места других голов отвечают своё,
     правила называют ожидаемый исход и вес его автора (RuleBook.predict, ZEP-24);
  1. восприятие — родительская метакогниция получает кадр, телесный вход и что почувствовал спинной мозг
     (FELT, ZEP-44); сама же считает ошибку ожидания и сигналы ценности в своём регионе:
     SEEKING и валентность «больно» (Parent.step, ZEP-36);
  2. оценка — правила сверяются с исходом, ожидание родительской метакогниции идёт мнением автора «сам»,
     новый исход мира пишется правилом «физика» (rules.meet); потенциал внимания из
     удивления, неуверенности головы и ценности решает, достоин ли кадр фокуса
     (Salience, ZEP-28);
  3. запись — кандидаты соревнуются за слоты рабочей памяти (workspace.py):
     ситуация (r_t, регион, удивление, p, правило, что почувствовал), фокус (допущенный регион),
     цель (регион с наибольшим прогрессом SEEKING); победители видны всем, слоты стареют.

Спинной мозг в такт не входит, он ниже (§15): рефлекс уже сработал в теле, такт видит
журнал дуги с задержкой. Порядок на толчок: такт t0 — рефлекс, t0+1 — «больно» (валентность
в ценности), t0+2 — событие гнезда сознания (будущей головы); запустить рефлекс такт не может.

Чего в такте нет: выбора действия (только после рождения, §5) и обучения медленных
весов (родительская метакогниция учится так, как её включили: днём только быстрая память, см. Parent.step).
Кадры без полного контекста (t < CONTEXT) воспринимаются, но не оцениваются:
τ, голова и SEEKING определены только на кадрах с полным контекстом.

Порт голов (гексагональная схема, ZEP-63): головы живут выше, в heads/, и такт их не
импортирует. До кадра он зовёт heads.before(parent, command, errs), берёт из ответа "confidence"
(p метакогниции или None), а остальное кладёт в сигналы такта (места голов). После оценки,
если у голов есть after, отдаёт им сигналы такта (правило, которое ждало кадр, и сбылось ли).

Регион — игра, в которой меряется прогресс и живут правила: её называет выбор игры
(GameChoice, ZEP-28) по ситуации клипа, без него — источник утробы (clip.source).
Сон правил (RuleBook.sleep) в такт не входит: это медленный темп (§6).
"""

import math

import numpy as np

from parent.mind.rules import glance, meet
from parent.mind.salience import Salience, situation
from parent.mind.workspace import Workspace
from parent.parent import CONTEXT
from spine.reflex import FELT
from worlds.prenatal.womb import BODY_DIM, N_CMD, body_of, felt_of, source_of


class Cycle:
    def __init__(self, parent, heads=None, games=None, book=None, workspace=None):
        """parent — родительская метакогниция с влечением (gestation.born);
        heads — порт голов (метод before: heads.meta.ConfidenceHead, heads.nest.Nest) или None;
        games — выбор игры (GameChoice) или None: регион = источник;
        book — правила (rules.calibrate) или None, пока их нет."""
        if parent.seeking is None:
            raise ValueError(
                "у родительской метакогниции нет влечения SEEKING: родительская метакогниция берётся при рождении (born)"
            )
        self.parent, self.heads, self.games, self.book = parent, heads, games, book
        self.salience = Salience(parent.seeking.tau)
        self.workspace = Workspace() if workspace is None else workspace
        self.errs, self.n = [], 0  # n — тактов прожито: время рождения правил
        self.journal, self._last = [], {}  # журнал слотов фокуса и цели: (такт, слот, что, чьё)

    def reset(self):
        """Новый клип: контекст родительской метакогниции и ошибки сброшены; рабочая память и статистика
        внимания живут дальше (цель и фокус переживают смену сцены)."""
        self.parent.reset()
        self.errs = []

    def tick(self, frame, body=None, region=None, felt=None):
        """Один такт; region=None — регион родительской метакогниции остаётся прежним; felt — FELT спинного мозга.
        Возвращает (что в слотах после записи, сигналы такта или None без контекста)."""
        t, ws = self.parent, self.workspace
        if region is not None:
            t.region = region
        body = np.zeros(BODY_DIM) if body is None else np.asarray(body, float)
        full = len(t.rs) >= CONTEXT
        said, rule = {}, None
        if full:  # 0. до кадра: головы через порт и ожидание правил
            if self.heads is not None:
                said = self.heads.before(t, body[:N_CMD], self.errs)
            if self.book is not None:
                r_t, pending = t.rs[-1], glance(t, body[:N_CMD])
                rule = self.book.predict(*pending[:2], t.region)
        p = said.get("confidence")
        err = t.step(frame, body, felt)  # 1. восприятие (+ ценность в родительской метакогниции)
        self.errs.append(err)
        self.n += 1
        signals = decision = None
        felt_now = dict(zip(FELT, t.felts[-1].tolist(), strict=True))
        if full:  # 2. оценка
            value = t.values[-1]
            signals = {**value, **self.salience.observe(err, p, value["value"]), **said, "confidence": p}
            signals["region"], signals["felt"] = t.region, felt_now
            if self.book is not None:
                signals["rule_hits"] = meet(self.book, *pending, t.rs[-1] - r_t, t.region, self.n)
                if rule is not None:
                    signals["rule"] = {"index": rule[2], "author": self.book.rules[rule[2]].author}
            if hasattr(self.heads, "after"):  # порт «после кадра»: исход для голов, решение сознания
                decision = self.heads.after(signals)
        surprise = None if signals is None else signals["surprise"]
        seen = {"r": t.rs[-1].copy(), "region": t.region, "surprise": surprise, "confidence": p}
        seen["rule"] = None if rule is None else {"index": rule[2], "weight": rule[1]}
        seen["felt"] = felt_now
        ws.offer("situation", seen, math.inf, "parent")  # 3. запись: восприятие всегда новое
        if signals is not None:
            if decision is not None:  # ведёт сознание (ZEP-17): его решение и есть фокус
                if decision["focus"] is not None:
                    ws.offer("focus", *decision["focus"], "consciousness")
            elif signals["admit"]:  # сознания ещё нет: фокус по потенциалу внимания
                ws.offer("focus", t.region, signals["potential"], "salience")
            goal = t.seeking.interest()
            if goal is not None and t.seeking.lp[goal] > 0:
                ws.offer("goal", goal, t.seeking.lp[goal], "seeking")
        out = ws.broadcast()
        self._log(out)
        ws.tick()
        return out, signals

    def _log(self, out):
        """Журнал слотов: кто и что положил в фокус и цель, когда победитель сменился."""
        for slot in ("focus", "goal"):
            got = out[slot]
            now = None if got is None else (got.content, got.source)
            if now != self._last.get(slot):
                self.journal.append((self.n, slot, *(now or (None, None))))
                self._last[slot] = now

    def region_of(self, clip):
        """Игра клипа: выбор игры по ситуации клипа (родительская метакогниция только смотрит), иначе источник."""
        return source_of(clip) if self.games is None else self.games.choose(situation(self.parent, clip))

    def live(self, clip, region=None):
        """Прожить клип такт за тактом с начала; телесный вход из clip.body.
        region=None — регион называет region_of(clip)."""
        region = self.region_of(clip) if region is None else region
        self.reset()
        return [
            self.tick(f, b, region, s) for f, b, s in zip(clip, body_of(clip), felt_of(clip), strict=True)
        ]
