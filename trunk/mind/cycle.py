"""Такт первой головы: восприятие → оценка → запись (ZEP-27, спека §14).

Один ход, через который проходят все участники (Standard Model of the Mind,
Laird, Lebiere & Rosenbloom 2017: цикл ~50 мс, модули говорят только через буферы):
  1. восприятие — ствол получает кадр и телесный вход, отдаёт ошибку ожидания и r_t;
  2. оценка — SEEKING переводит ошибку в удивление, прогресс и ценность (ZEP-23);
  3. запись — кандидаты соревнуются за слоты рабочей памяти (trunk/mind/workspace.py),
     победители видны всем (broadcast), слоты стареют.

Чего в такте нет: выбора действия (только после рождения, §5) и обучения медленных
весов (ствол учится так, как его включили: днём только быстрая память, см. Trunk.step).
Кадры без полного контекста (t < CONTEXT) воспринимаются, но не оцениваются:
τ определено только на кадрах с полным контекстом.

Регион — ситуация, в которой меряется прогресс; пока его задаёт вызывающий
(клип, источник), потом его даст выбор игры (ZEP-28).
"""

import math

from trunk.mind.workspace import Workspace
from trunk.trunk import CONTEXT
from worlds.womb import body_of


class Cycle:
    def __init__(self, trunk, seeking, workspace=None):
        """trunk — ствол (Trunk), seeking — его ценность (Seeking с τ этого ствола)."""
        self.trunk, self.seeking = trunk, seeking
        self.workspace = Workspace() if workspace is None else workspace

    def tick(self, frame, body=None, region=0):
        """Один такт. Возвращает (что в слотах после записи, сигналы ценности или None)."""
        ws, full = self.workspace, len(self.trunk.rs) >= CONTEXT
        err = self.trunk.step(frame, body)  # 1. восприятие
        value = self.seeking.observe(err, region) if full else None  # 2. оценка
        surprise = None if value is None else value["surprise"]
        situation = {"r": self.trunk.rs[-1].copy(), "region": region, "surprise": surprise}
        ws.offer("situation", situation, math.inf, "trunk")  # 3. запись: восприятие всегда новое
        if value is not None:
            ws.offer("focus", region, surprise, "seeking")
            goal = self.seeking.interest()
            if goal is not None and self.seeking.lp[goal] > 0:
                ws.offer("goal", goal, self.seeking.lp[goal], "seeking")
        seen = ws.broadcast()
        ws.tick()
        return seen, value

    def live(self, clip, region=0):
        """Прожить клип такт за тактом с начала (контекст ствола сброшен); телесный вход из clip.body.
        Рабочая память между клипами не стирается: цель и фокус переживают смену сцены."""
        self.trunk.reset()
        return [self.tick(f, b, region) for f, b in zip(clip, body_of(clip), strict=True)]
