"""Повтор вслух (ZEP-113): слово мамы → повтор своим трактом с подстройкой на слух → колонки.

Навык сознания heads.consciousness.Voice (как в вехе 2.8), тракт worlds.room3d.voice; цель — сам звук
слова мамы из микрофона. Повтор длиной как её слово и с последней попытки (ZEP-125); её голос сразу
после повтора — похвала, попытка становится опорой (ZEP-127). Карта «поза → звук» живёт в жизни.
"""

import logging
import pickle
import queue
import threading
import time

import numpy as np

from heads.consciousness import Voice, distance
from worlds.postnatal.mother import record
from worlds.room3d import voice as tract

VOICE_MEMORY = "voice_memory.pkl"  # карта «поза → звук» до одной жизни (ZEP-113): переезжает в неё
BABBLE = 150  # слов лепета перед первой сессией, как в вехе 2.8 (VOICE_BABBLE)
TRIES = 4  # проб подстройки на слух на слово (VOICE_TRIES)
WORD_SECONDS = (0.3, 1.2)  # с: повтор длиной как слово мамы, в этих пределах (ZEP-125)
PRAISE = (0.2, 2.0)  # с после конца повтора: голос мамы в этом окне — похвала (ZEP-127, Goldstein 2003)


def legacy(life, name):
    """Часть мозга, сохранённая до одной жизни (pickle рядом с сессиями), или None."""
    path = life.dir.parent / name
    return pickle.loads(path.read_bytes()) if path.exists() else None


def _play(sound, rate):
    """В колонки и дождаться конца (sounddevice из группы mother)."""
    record.sounddevice.play(sound, rate)
    record.sounddevice.wait()


class Speaker:
    """Повтор вслух (ZEP-113): слово мамы → повтор своим трактом с подстройкой на слух → колонки.

    Трактом говорит в своём потоке: синтез ~1 с на пробу, а микрофон ждать не может."""

    def __init__(self, life, seed, view, play=_play, babble=BABBLE, clock=time.monotonic):
        self.view, self.play, self.lock, self.clock = view, play, life.lock, clock
        self.last = None  # (слово, позы, когда договорил) — ждёт отклика мамы (ZEP-127)
        self.rng = np.random.default_rng([seed * 100 + 81, len(life.days)])  # своя случайность у каждого дня
        self.speaking, self.jobs = threading.Event(), queue.Queue()
        self.heard = {}  # слово → расстояние последнего повтора до слова мамы (панель «Жизнь»)
        self.skill = life.grow(
            "consciousness/voice",
            lambda: (None if life.days else legacy(life, VOICE_MEMORY)) or self._babble(babble),
            fresh=Voice,
        )
        threading.Thread(target=self._work, daemon=True).start()

    def _babble(self, babble):
        print(f"лепет: {babble} слов своим трактом (один раз, ~{babble // 60 + 1} мин)…", flush=True)
        skill = Voice()
        for _ in range(babble):
            poses = tract.babble(self.rng)
            skill.babbled(poses, tract.hear(poses))
        return skill

    def say(self, word, audio, rate):
        """Повторить слово word по его звуку audio (int16 или float, rate Гц)."""
        self.jobs.put((word, np.asarray(audio, float), rate))

    def call(self):
        """Зов мамы (ZEP-115): своё слово из лепета, без подстройки — хнычет, как умеет."""
        self.jobs.put((None, None, None))

    def _work(self):
        while True:
            job = self.jobs.get()
            try:
                self._do(*job)
            except Exception as e:  # поток голоса не должен умирать молча (ZEP-125)
                self.view.said(f"⚠️ не смог повторить: {e}")
                logging.getLogger("maggot").exception("голос: %r", e)  # тревога (диск А)
            finally:
                self.jobs.task_done()

    def _do(self, word, audio, rate):
        """Одно задание голоса: зов (word None) или повтор слова."""
        if word is None:
            poses = self.skill.poses[self.rng.integers(len(self.skill.poses))]
            self._play(poses, tract.SAY)
            self.view.said("😢 зовёт маму")
            return
        seconds = float(np.clip(len(audio) / rate, *WORD_SECONDS))  # длиной как слово мамы
        target = tract.ear(audio, rate)

        def hear(poses):
            return tract.hear(poses, seconds)

        start, praised = self.skill.best.get(word), self.skill.praised.get(word)
        poses, heard, first = self.skill.repeat(target, hear, tract.nudge, self.rng, TRIES, start, praised)
        with self.lock:
            self.skill.babbled(poses, heard)  # свой повтор — тоже в карту: через сессии ближе
            self.skill.best[word] = poses  # следующий повтор этого слова — с этого места
        self._play(poses, seconds)
        self.last = (word, poses, self.clock())
        d = distance(heard, target)
        self.heard[word] = d
        self.view.said(f"«{word}» — криво-косо: {d:.2f} до твоего (с первой попытки {first:.2f})")

    def answered(self):
        """Мама заговорила: если сразу после повтора (окно PRAISE) — это похвала, попытка запомнена."""
        if self.last is None or self.speaking.is_set():
            return
        word, poses, end = self.last
        late = self.clock() - end
        if late > PRAISE[1]:
            self.last = None
        elif late >= PRAISE[0]:
            with self.lock:
                self.skill.praise(word, poses)
            self.last = None
            self.view.said(f"😊 похвала дошла: «{word}» — так и буду")

    def _play(self, poses, seconds):
        self.speaking.set()
        try:
            self.play(tract.say(poses, seconds), tract.SR)
        finally:
            self.speaking.clear()

    def close(self):
        """Договорить очередь (карта — в жизни, её сохраняет talk)."""
        self.jobs.join()
