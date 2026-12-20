"""Живой разговор с окном (ZEP-92): python -m runs.live data/mother/s001 --seed 1001 --minutes 20.

Решение Zephyr 19.12: отдельный запуск в runs, мир (worlds) остаётся без модели. Живой режим мамы
(worlds.postnatal.mother: сцены, микрофон, Whisper фраза за фразой, сессия того же вида) плюс то, что
Опарыш делает в этот миг: зрение сида (2.3) смотрит сцену эпизода, слово — грань в связке сознания
(heads.binding.Words) учится на каждой фразе. Окно — Rerun (rerun.io, живой просмотрщик):
  сцена   — кадры, которые он видит;
  услышал — слова мамы и к какому эпизоду они легли;
  ждёт    — какие из 22 слов он ждёт к этой сцене (столбики);
  связь/<слово> — вероятность верного слова среди 22 к сцене, когда мама его назвала: растёт — учится.
3D-комната (ZEP-100, по умолчанию; питч world3d, шаг 4): эпизод расписания — комната worlds.room3d с
его понятиями: сидит ToddlerBot, глаза сведены на первое понятие и следят за ним, событие — физикой
(падает — роняем, катится и едет — толкаем, прыгает — подбрасываем). Каждый такт микрофона (0,1 с)
мир догоняет время кадрами по 1/20 с; в окно — левый и правый глаз сквозь сетчатку дня и 3D-сцена сбоку
с лучом взгляда (rr.Pinhole, rr.Arrows3D). Зрение сознания (2.3) смотрит кадр серым 64×64 — среднее двух
глаз; признак эпизода для связки слов — среднее увиденного с начала эпизода (гипотеза: в 2D — среднее
всех кадров эпизода). --flat — прежний 2D-мир.
Одна жизнь (ZEP-118, runs/live/life.py): весь мозг — data/mother/life/ (data/ не в git); первый запуск
рождает его, каждая сессия продолжает. Прежние words_head.pkl и voice_memory.pkl переезжают в жизнь.
После сессии — ночь (ZEP-120): подсознание учит образ дня (сны), связка слов проигрывает пары дня.
Отвечает голосом (ZEP-113): узнал одно из 22 слов — повторяет его своим трактом, как в вехе 2.8
(навык сознания heads.consciousness.Voice, тракт worlds.room3d.voice), в колонки; цель — сам звук
слова мамы из микрофона. Пока он говорит, микрофон молчит (себя он слышит своим ухом, а не Whisper).
Карта «поза → звук» живёт в жизни; повторы её пополняют.
Окно — во вкладке браузера (ZEP-114, runs/live/window.py; --native — своё окно Rerun): мама кликает
предмет в 3D — «мамин взгляд», совместное внимание (Tomasello): глаза Maggot переводятся на него,
и признак эпизода для её слова считается с этого мига.
"""

import argparse
import pickle
import queue
import sys
import threading
import time
from itertools import pairwise
from pathlib import Path

import numpy as np

from heads.binding import TAU, WORD_STEPS, Words
from heads.consciousness import Voice, distance
from heads.subconscious import Longing
from runs.live.life import SEEN_EVERY, Life, birth, seeing
from runs.live.report import vitals
from runs.live.window import HINT, Rerun, browser
from worlds.postnatal import world
from worlds.postnatal.mother import align, journal, record, schedule, transcribe
from worlds.postnatal.mother.__main__ import live
from worlds.postnatal.mother.words import WORDS, concept, tokenize
from worlds.room3d import body as toddler
from worlds.room3d import meadow, scans
from worlds.room3d import room as room3d
from worlds.room3d import voice as tract

HEAD = "words_head.pkl"  # голова слов до одной жизни: переезжает в неё (ZEP-118)
VOICE_MEMORY = "voice_memory.pkl"  # карта «поза → звук» до одной жизни (ZEP-113): переезжает в неё
BABBLE = 150  # слов лепета перед первой сессией, как в вехе 2.8 (VOICE_BABBLE)
TRIES = 4  # проб подстройки на слух на слово (VOICE_TRIES)
RECENT = 30.0  # с звука мамы, из которых берётся слово для повтора
WORD_SECONDS = (0.3, 1.2)  # с: повтор длиной как слово мамы, в этих пределах (ZEP-125)
BANDS = 32  # полос спектра голоса
PRAISE = (0.2, 2.0)  # с после конца повтора: голос мамы в этом окне — похвала (ZEP-127, Goldstein 2003)
VOICE_RMS = 0.02  # громкость блока, с которой «мама говорит» (тоска утихает, ZEP-115)


def spectrum(block, rate=record.RATE, bands=BANDS, top=4000.0):
    """Спектр блока микрофона: громкость в bands полосах до top Гц (как эквалайзер)."""
    f = np.fft.rfftfreq(len(block), 1 / rate)
    a = np.abs(np.fft.rfft(np.asarray(block, float) / 32768.0))
    edges = np.linspace(0, top, bands + 1)
    return np.array([a[(f >= lo) & (f < hi)].mean() for lo, hi in pairwise(edges)])


class Mute:
    """Выключатель микрофона: Enter в терминале. Выключенный микрофон пишет тишину (время идёт)."""

    def __init__(self, keys=sys.stdin):
        self.on = False
        threading.Thread(target=self._listen, args=(keys,), daemon=True).start()

    def _listen(self, keys):
        for _ in keys:
            self.on = not self.on


def probs(head, scene):
    """Вероятности 22 слов к сцене (softmax сходства с температурой головы); незнакомые — сходство 0."""
    s = np.array([head.match(w, [scene])[0] for w in WORDS]) / TAU
    e = np.exp(s - s.max())
    return e / e.sum()


class Flat:
    """Источник сцены — 2D-мир (ZEP-92): кадры эпизода целиком, признак — среднее зрения по ним."""

    def __init__(self, seed, see):
        self.seed, self.see, self.cache = seed, see, {}

    def _scene(self, ep):
        if ep.i not in self.cache:
            frames = world.scene(ep, seed=self.seed * 100 + ep.i).sharp  # глаза сознания 64×64 (ZEP-96)
            self.cache = {ep.i: (frames, self.see(frames).mean(0))}  # держим только текущий эпизод
        return self.cache[ep.i]

    def vec(self, ep):
        return self._scene(ep)[1]

    def show(self, ep, t, view):
        frames = self._scene(ep)[0]
        view.scene(frames[min(len(frames) - 1, int((t - ep.t0) * world.FPS))])

    def point(self, name):
        """В 2D-кадре смотреть некуда, кроме сцены: мамин взгляд не меняет ничего."""
        return False


KICK = {"катится": (0.4, 0.0, 0.0), "едет": (0.4, 0.0, 0.0), "прыгает": (0.0, 0.0, 1.5)}  # м/с
DROP = 0.4  # «падает»: с какой высоты, м


def fetch_room():
    """Модели комнаты (тело, сканы, поляна) — один раз; уже скачанное не качается."""
    toddler.fetch()
    scans.fetch()
    meadow.fetch()


def gray(eyes):
    """Оба глаза (2, 64, 64, 3) uint8 → кадр 64×64 серым в [0, 1] для зрения сознания."""
    return eyes.astype(np.float32).mean((0, 3)) / 255.0


class Room3D:
    """Источник сцены (ZEP-100): эпизод — 3D-комната, кадр — оба глаза и взгляд."""

    def __init__(self, seed, see, dreamer=None, **room):
        self.seed, self.see, self.room_kw = seed, see, room
        self.dreamer, self.dream_at = dreamer, 0  # образ дня подсознания (ZEP-120): кадр раз в SEEN_EVERY с
        self.room, self.ep, self.seen = None, None, {}  # seen: эпизод → (сумма признаков, кадров)
        self.target = None  # куда показала мама (ZEP-114); None — глаза на первом понятии

    def point(self, name):
        """Мамин взгляд (ZEP-114): предмет этого эпизода — глаза переводятся на него (следование за
        взглядом), и признак эпизода для слова считается заново, с этого мига (гипотеза: что видел до
        сдвига внимания, к слову мамы не относится). Нет такого предмета — False."""
        if self.room is None or name not in self.room.names:
            return False
        self.target = name
        self.seen.pop(self.ep, None)
        return True

    def _start(self, ep):
        if self.room is not None:
            self.room.close()
        self.room, self.ep = room3d.Room(ep.concepts, seed=self.seed * 100 + ep.i, **self.room_kw), ep.i
        self.target, self.dream_at = None, 0
        first = ep.concepts[0]
        if ep.event == "падает":
            self.room.drop(first, DROP)
        if ep.event in KICK:
            self.room.push(first, KICK[ep.event])
        self._see(self.room.eyes())

    def _see(self, eyes):
        x = self.see(gray(eyes)[None])[0]
        total, n = self.seen.get(self.ep, (0.0, 0))
        self.seen[self.ep] = (total + x, n + 1)
        return eyes

    def vec(self, ep):
        """Признак эпизода для связки слов: среднее увиденного в нём (не начат — начать)."""
        if ep.i not in self.seen:
            self._start(ep)
        total, n = self.seen[ep.i]
        return total / n

    def show(self, ep, t, view):
        """Догнать мир до времени t сессии и показать глаза, их позы, луч взгляда и предметы."""
        if ep.i != self.ep:
            self._start(ep)
        room = self.room
        while room.frame < int((t - ep.t0) * room3d.FPS):
            room.step()
            room.look(room.where(self.target or ep.concepts[0]))  # глаза — за первым понятием или за мамой
        eyes = self._see(room.eyes())
        if self.dreamer is not None and room.frame >= self.dream_at:
            self.dreamer.see(eyes)
            self.dream_at = room.frame + round(SEEN_EVERY * room3d.FPS)
        poses, origin, point = room.gaze()
        view.room(eyes, poses, origin, point, {n: room.where(n) for n in ep.concepts})
        view.mother(room.where(self.target) if self.target else None)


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
            lambda: (None if life.days else _legacy(life, VOICE_MEMORY)) or self._babble(babble),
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
                print(f"голос: {e!r}", file=sys.stderr, flush=True)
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


class Mind:
    """Что Опарыш делает во время разговора: смотрит эпизод, слышит слово, учит связь, повторяет."""

    def __init__(self, source, episodes, head, view, speaker=None, rate=record.RATE, longing=None, life=None):
        self.source, self.eps, self.head, self.view, self.life = source, episodes, head, view, life
        self.longing = longing or Longing()  # тоска по маме (ZEP-115)
        self.shown, self.muted = -1, False
        self.speaker, self.rate, self.sound, self.start = speaker, rate, [], 0  # звук мамы за RECENT с

    def listen(self, block):
        """Блок микрофона — в память уха (последние RECENT с)."""
        self.sound.append(block)
        while len(self.sound) > 1 and sum(map(len, self.sound)) - len(self.sound[0]) >= RECENT * self.rate:
            self.start += len(self.sound.pop(0))

    def miss(self, dt, voice):
        """Такт тоски (ZEP-115): голос мамы и объятие успокаивают; сильно соскучился — зовёт."""
        self.view.longing(self.longing.step(dt, voice, self.longing.held))
        if self.longing.calls() and self.speaker is not None:
            self.speaker.call()
        if voice and self.speaker is not None:
            self.speaker.answered()  # отклик сразу после повтора — похвала (ZEP-127)

    def clip(self, t0, t1):
        """Звук мамы между t0 и t1 с сессии (что ещё в памяти)."""
        audio = np.concatenate(self.sound) if self.sound else np.zeros(0)
        a, b = (max(int(t * self.rate) - self.start, 0) for t in (t0, t1))
        return audio[a:b]

    def tick(self, t):
        """Блок микрофона: показать кадр сцены, которую он видит сейчас."""
        ep = schedule.at(self.eps, t)
        if self.life is not None:
            self.life.clock = t
        if ep is None:
            return
        self.view.at(t)
        self.source.show(ep, t, self.view)
        if ep.i != self.shown:
            self.shown = ep.i
            self.view.now(ep.caption().replace(":", ""), self.muted)
            self.view.expects(probs(self.head, self.source.vec(ep)))

    def hear(self, word):
        """Слово мамы: к эпизоду (с задержкой взгляда), учит связь, показывает, что ждёт."""
        t = max((word.t0 + word.t1) / 2 - align.LAG, 0.0)
        ep = schedule.at(self.eps, t)
        self.view.at(t)
        self.view.heard(f"«{word.text}» — про {ep.caption() if ep else 'вне сцены'}")
        if ep is None:
            return
        x = self.source.vec(ep)
        said = [concept(w) or w for w in tokenize(word.text)]
        lock = self.life.lock if self.life is not None else threading.RLock()
        with lock:
            self.head.learn(said, x, self.longing.steps(WORD_STEPS))  # спокойный учит полным шагом
        if self.life is not None:
            self.life.save()  # каждое услышанное слово — сразу в жизнь (ZEP-125)
            self.view.vitals(vitals(self.life, self.speaker.heard if self.speaker else None))
        p = probs(self.head, x)
        self.view.expects(p)
        for w in said:
            if w in WORDS:
                self.view.bond(w, float(p[WORDS.index(w)]))
                if self.speaker is not None:
                    self.speaker.say(w, self.clip(word.t0, word.t1), self.rate)


class _Tap:
    """Микрофон с подсмотром: каждый блок — ещё и такт для Mind (время по сэмплам, как в записи)."""

    def __init__(self, mic, mind, mute=None, rate=record.RATE):
        self.mic, self.mind, self.mute, self.rate, self.n = mic, mind, mute, rate, 0

    def __iter__(self):
        for block in self.mic:
            muted = self.mute is not None and self.mute.on
            if muted != self.mind.muted:
                self.mind.muted, self.mind.shown = muted, -1  # перерисовать «сейчас»
            speaking = self.mind.speaker is not None and self.mind.speaker.speaking.is_set()
            heard = np.zeros_like(block) if muted or speaking else block  # свой голос — не в Whisper
            self.n += len(heard)
            self.mind.listen(heard)
            self.mind.tick(self.n / self.rate)
            rms = float(np.sqrt(np.mean((heard / 32768.0) ** 2)))
            self.mind.view.level(rms, spectrum(heard, self.rate))
            self.mind.miss(len(block) / self.rate, rms >= VOICE_RMS)
            yield heard


def _legacy(life, name):
    """Часть мозга, сохранённая до одной жизни (pickle рядом с сессиями), или None."""
    path = life.dir.parent / name
    return pickle.loads(path.read_bytes()) if path.exists() else None


def talk(
    session_dir,
    seed,
    minutes,
    mic,
    screen,
    model,
    view,
    see,
    speech=record.silero,
    mute=None,
    source=None,
    speaker=None,
    longing=None,
    life=None,
):
    """Живая сессия с окном — день жизни: мозг берётся из жизни и сохраняется в неё (ZEP-118).

    source — откуда сцена: Flat (2D-мир, по умолчанию здесь) или Room3D (3D-комната).
    speaker — повтор вслух (Speaker, ZEP-113); без него молчит.
    longing — тоска по маме (heads.subconscious.Longing, ZEP-115); без неё — из жизни.
    life — жизнь (runs.live.life.Life); без неё — открыть рядом с сессиями.
    """
    life = life or Life.open(Path(session_dir).parent, seed)
    eps = schedule.make(seed, minutes)
    source = source or Flat(seed, see)
    dim = len(source.vec(eps[0]))
    head = life.grow(
        "consciousness/words",
        lambda: (None if life.days else _legacy(life, HEAD)) or Words(dim, seed),
        fresh=lambda: Words(dim, seed),
    )
    longing = longing or life.grow("subconscious/longing", Longing, fresh=Longing)
    mind = Mind(source, eps, head, view, speaker, longing=longing, life=life)
    heard = record.Listener(model, hear=mind.hear, speech=speech)
    life.begin(Path(session_dir).name)
    try:
        path = live(session_dir, seed, minutes, _Tap(mic, mind, mute), screen, heard)
        if speaker is not None:
            speaker.close()
    finally:  # как бы сессия ни кончилась — день в журнал, ночь (ZEP-120), запись (ZEP-125)
        longing.held = False  # объятие кончилось с сессией
        life.close_day()
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m runs.live")
    ap.add_argument("dir")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--minutes", type=float, default=20.0)
    ap.add_argument("--model", default=transcribe.LIVE_MODEL)
    ap.add_argument("--flat", action="store_true", help="прежний 2D-мир вместо 3D-комнаты")
    ap.add_argument("--quiet", action="store_true", help="не повторять слова вслух")
    ap.add_argument(
        "--native", action="store_true", help="своё окно Rerun вместо вкладки браузера (без кликов)"
    )
    a = ap.parse_args(argv)
    left = journal.check_budget(Path(a.dir).parent, a.minutes)
    model = transcribe.load_model(a.model)
    life = Life.open(Path(a.dir).parent, a.seed)
    if life.born:
        print(f"продолжаю жизнь: день {len(life.days) + 1}", flush=True)
    else:
        print("рождается (один раз за жизнь): утроба, головы, зрение…", flush=True)
    birth(life, a.seed)  # у родившегося — только новые части
    see = seeing(life)  # зрение дня в 3D-комнате, в масштабе дня рождения (ZEP-125)
    source = None
    if not a.flat:
        print("модели комнаты (один раз качаются)…", flush=True)
        fetch_room()
        source = Room3D(a.seed, see, dreamer=life.parts["subconscious/dreamer"])
    print(HINT, flush=True)
    view, mute = Rerun(room=not a.flat, web=not a.native), Mute()
    speaker = None if a.quiet else Speaker(life, a.seed, view)
    longing = life.parts["subconscious/longing"]
    source = source or Flat(a.seed, see)

    def run():
        screen = record.Screen() if a.native else _Blank()  # во вкладке сцена — в «Сейчас на сцене»
        mic = record.microphone()
        talk(
            a.dir,
            a.seed,
            a.minutes,
            mic,
            screen,
            model,
            view,
            see,
            mute=mute,
            source=source,
            speaker=speaker,
            longing=longing,
            life=life,
        )
        print(f"{a.dir}: живая сессия с окном сохранена, бюджета останется {left:.2f} ч", flush=True)

    def point(name):  # мама показала на предмет (ZEP-114): совместное внимание
        if source.point(name):
            view.heard(f"👉 мама показывает: {name}")

    def hug(on):  # клик по самому Maggot — обнимает, пока он выделен (ZEP-115)
        longing.held = on

    try:
        if a.native:
            run()
        else:
            browser(view, run, point, hug)
    finally:  # Ctrl+C или закрыли окно посреди сессии: прожитое не теряется (ZEP-125)
        life.close_day()
    return 0


class _Blank:
    """Окно сцены для мамы не нужно, когда всё во вкладке браузера (matplotlib не живёт в чужом потоке)."""

    def show(self, *a):
        pass
