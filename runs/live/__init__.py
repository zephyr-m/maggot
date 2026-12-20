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
и признак эпизода для её слова считается с этого мига. Рядом — окно MuJoCo (ZEP-126, runs/live/game.py;
--no-game — без него): та же комната как 3D-игра, двойной клик по предмету — тот же мамин взгляд.
"""

import argparse
import contextlib
import logging
import os
import sys
import threading
from itertools import pairwise
from pathlib import Path

import numpy as np

from heads.binding import TAU, WORD_STEPS, Words
from heads.subconscious import Longing, Sleep
from runs.live import checkup, doze, world
from runs.live.flat import Flat
from runs.live.game import Game
from runs.live.life import SEEN_EVERY, Life, birth, seeing
from runs.live.pulse import Pulse
from runs.live.report import vitals
from runs.live.speaker import Speaker, legacy
from runs.live.window import HINT, Rerun, alarms, browser
from worlds.postnatal.mother import align, journal, record, schedule, transcribe
from worlds.postnatal.mother.__main__ import live
from worlds.postnatal.mother.words import WORDS, concept, tokenize
from worlds.room3d import body as toddler
from worlds.room3d import meadow, scans
from worlds.room3d import room as room3d

HEAD = "words_head.pkl"  # голова слов до одной жизни: переезжает в неё (ZEP-118)
RECENT = 30.0  # с звука мамы, из которых берётся слово для повтора
BANDS = 32  # полос спектра голоса
EDGE = 0.15  # с запаса по краям слова: метки слов Whisper режут его конец (как поправляет WhisperX)
DAY = 20 * 60.0  # с: сессия по умолчанию — его день бодрствования (ZEP-134)
VITALS_EVERY = 2.0  # с: панель «Жизнь» обновляется на ходу, не только после слова
VOICE_RMS = 0.02  # громкость блока, с которой «мама говорит» (тоска утихает, ZEP-115)
STOP_WAIT = 60.0  # с: столько при выходе ждём, пока разговор допишет сессию (ZEP-132)
LOGS = Path(__file__).resolve().parents[2] / "logs" / "live"  # журналы сессий — в git (Zephyr 20.12)


def log_path(session):
    """Журнал сессии: logs/live/<имя папки сессии>.log, у каждого запуска свой."""
    LOGS.mkdir(parents=True, exist_ok=True)
    name = Path(session).name
    return LOGS / f"{name}.log"


def spectrum(block, rate=record.RATE, bands=BANDS, top=4000.0):
    """Спектр блока микрофона: громкость в bands полосах до top Гц (как эквалайзер)."""
    f = np.fft.rfftfreq(len(block), 1 / rate)
    a = np.abs(np.fft.rfft(np.asarray(block, float) / 32768.0))
    edges = np.linspace(0, top, bands + 1)
    return np.array([a[(f >= lo) & (f < hi)].mean() for lo, hi in pairwise(edges)])


class Mute:
    """Выключатель микрофона (on — выключен): кнопка во вкладке (ZEP-131), а в --native — Enter в
    терминале (keys). Выключенный микрофон пишет тишину (время идёт)."""

    def __init__(self, keys=None):
        self.on = False
        if keys is not None:
            threading.Thread(target=self._listen, args=(keys,), daemon=True).start()

    def toggle(self):
        self.on = not self.on
        return self.on

    def _listen(self, keys):
        for _ in keys:
            self.toggle()


def probs(head, scene):
    """Вероятности 22 слов к сцене (softmax сходства с температурой головы); незнакомые — сходство 0."""
    s = np.array([head.match(w, [scene])[0] for w in WORDS]) / TAU
    e = np.exp(s - s.max())
    return e / e.sum()


KICK = {"катится": (0.4, 0.0, 0.0), "едет": (0.4, 0.0, 0.0), "прыгает": (0.0, 0.0, 1.5)}  # м/с
DROP = 0.4  # «падает»: с какой высоты, м
MOVED = 0.01  # сдвиг предмета за кадр, м: меньше — стоит, сознанию ловить нечего (ZEP-141)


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

    def __init__(self, seed, see, dreamer=None, pulse=None, **room):
        self.seed, self.see, self.room_kw, self.pulse = seed, see, room, pulse  # pulse — runs.live.pulse
        self.dreamer, self.dream_at = dreamer, 0  # образ дня подсознания (ZEP-120): кадр раз в SEEN_EVERY с
        self.room, self.ep, self.seen = None, None, {}  # seen: эпизод → (сумма признаков, кадров)
        self.focus = None  # на что сейчас смотрят глаза (панель «Жизнь»)
        self.target = None  # куда показала мама (ZEP-114); None — глаза на первом понятии
        self.caught, self.where = None, {}  # что сознание взяло в фокус (ZEP-141); где был каждый предмет
        self.game = None  # окно MuJoCo (ZEP-126, runs/live/game.py); None — без него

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
        self.target, self.dream_at, self.caught, self.where = None, 0, None, {}
        if self.pulse is not None:
            self.pulse.reset()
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

    def now(self):
        """Что сейчас в фокусе и пульс (удивление, любопытство, скука) — для панели «Жизнь»."""
        pulse = self.pulse.now if self.pulse is not None else {}
        return {**pulse, "focus": self.focus, "pointed": self.target is not None}

    def _catch(self, room, ep):
        """Сознание взяло кадр в фокус (ZEP-141, Г1 «как в утробе»): глаза — на предмет, что сдвинулся
        больше всех с прошлого кадра (удивляет то, что движется). Все стоят — фокус прежний."""
        now = {n: np.asarray(room.where(n), float) for n in ep.concepts}
        moved = {n: float(np.linalg.norm(now[n] - self.where[n])) for n in now if n in self.where}
        self.where = now
        if self.pulse is not None and self.pulse.caught and moved:
            name, d = max(moved.items(), key=lambda kv: kv[1])
            if d > MOVED:
                self.caught = name

    @world.eyes
    def vec(self, ep):
        """Признак эпизода для связки слов: среднее увиденного в нём (не начат — начать)."""
        if ep.i not in self.seen:
            self._start(ep)
        total, n = self.seen[ep.i]
        return total / n

    @world.eyes
    def show(self, ep, t, view):
        """Догнать мир до времени t сессии и показать глаза, их позы, луч взгляда и предметы."""
        if ep.i != self.ep:
            self._start(ep)
        room = self.room
        with (
            self.game.lock() if self.game is not None else contextlib.nullcontext()
        ):  # окно рисует те же данные
            while room.frame < int((t - ep.t0) * room3d.FPS):
                room.step()
                room.look(
                    room.where(self.target or self.caught or ep.concepts[0])
                )  # глаза — за мамой, за фокусом сознания или за первым понятием
        eyes = self._see(room.eyes())
        self.focus = self.target or self.caught or ep.concepts[0]
        if self.pulse is not None:
            self.pulse.see(eyes)
        self._catch(room, ep)
        if self.dreamer is not None and room.frame >= self.dream_at:
            self.dreamer.see(eyes)
            self.dream_at = room.frame + round(SEEN_EVERY * room3d.FPS)
        poses, origin, point = room.gaze()
        view.room(eyes, poses, origin, point, {n: room.where(n) for n in ep.concepts})
        view.mother(room.where(self.target) if self.target else None)
        if self.game is not None:
            self.game.show(room, origin, point, room.where(self.target) if self.target else None)


class Mind:
    """Что Опарыш делает во время разговора: смотрит эпизод, слышит слово, учит связь, повторяет."""

    def __init__(
        self, source, episodes, head, view, speaker=None, rate=record.RATE, longing=None, life=None, day=None
    ):
        self.source, self.eps, self.head, self.view, self.life = source, episodes, head, view, life
        self.longing = longing or Longing()  # тоска по маме (ZEP-115)
        self.shown, self.muted, self.pulsed = -1, False, 0.0
        self.day = day or DAY  # с: его день бодрствования — сессия (ZEP-134)
        self.awake, self.heard_word = 0.0, False  # с какого t копится сон; слово с прошлого такта
        self.rng = np.random.default_rng(len(life.days) if life is not None else 0)
        self.speaker, self.rate, self.sound, self.start = speaker, rate, [], 0  # звук мамы за RECENT с
        self.lock = threading.RLock()  # такт микрофона и слово из потока Whisper — по очереди (диск А)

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
        with self.lock:
            self._tick(t)

    def _tick(self, t):
        ep = schedule.at(self.eps, t)
        if self.life is not None:
            self.life.clock = t
        if ep is None:
            return
        self.view.at(t)
        self.source.show(ep, t, self.view)
        if self.life is not None and self.life.get("subconscious/sleep") is not None:  # сон (ZEP-134)
            now = self.source.now() if hasattr(self.source, "now") else None
            doze.tire(
                self.life,
                self.life.get("subconscious/sleep"),
                t - self.awake,
                self.day,
                now,
                self.heard_word,
            )
            self.awake, self.heard_word = t, False
            if doze.sleepy(self.life, self.longing):
                doze.doze(self.life, self.view, self.rng, getattr(self.source, "game", None))
        if self.life is not None and t - self.pulsed >= VITALS_EVERY:
            self.pulsed = t
            self.vitals()
        if ep.i != self.shown:
            self.shown = ep.i
            self.view.now(ep.caption().replace(":", ""), self.muted)
            self.view.expects(probs(self.head, self.source.vec(ep)))

    def vitals(self):
        """Панель «Жизнь»: что знает и что чувствует сейчас."""
        now = self.source.now() if hasattr(self.source, "now") else None
        self.view.vitals(vitals(self.life, self.speaker.heard if self.speaker else None, now))

    def hear(self, word):
        """Слово мамы (из потока Whisper): к эпизоду (с задержкой взгляда), учит связь, показывает, что ждёт."""
        with self.lock:
            self._hear(word)

    def _hear(self, word):
        t = max((word.t0 + word.t1) / 2 - align.LAG, 0.0)
        ep = schedule.at(self.eps, t)
        self.view.at(t)
        self.view.heard(f"«{word.text}» — про {ep.caption() if ep else 'вне сцены'}")
        if ep is None:
            return
        x = self.source.vec(ep)
        said = [concept(w) or w for w in tokenize(word.text)]
        self.heard_word = True  # новое слово — нагрузка дня (ZEP-134)
        lock = self.life.lock if self.life is not None else threading.RLock()
        with lock:
            self.head.learn(said, x, self.longing.steps(WORD_STEPS))  # спокойный учит полным шагом
        if self.life is not None:
            self.life.save()  # каждое услышанное слово — сразу в жизнь (ZEP-125)
            self.vitals()
        p = probs(self.head, x)
        self.view.expects(p)
        for w in said:
            if w in WORDS:
                self.view.bond(w, float(p[WORDS.index(w)]))
                if self.speaker is not None:
                    self.speaker.say(w, self.clip(word.t0 - EDGE, word.t1 + EDGE), self.rate)


def until(blocks, stop):
    """Блоки микрофона, пока не попросили остановиться (stop — threading.Event): цикл записи
    кончается штатно и пишет сессию, как по истечении срока (ZEP-132)."""
    for block in blocks:
        if stop.is_set():
            return
        yield block


class _Tap:
    """Микрофон с подсмотром: каждый блок — ещё и такт для Mind (время по сэмплам, как в записи)."""

    def __init__(self, mic, mind, mute=None, rate=record.RATE):
        self.mic, self.mind, self.mute, self.rate, self.n = mic, mind, mute, rate, 0

    def __iter__(self):
        with world.World(self.mind.tick) as clock:  # мир в своём потоке: микрофон его не ждёт (ZEP-146)
            for block in self.mic:
                muted = self.mute is not None and self.mute.on
                if muted != self.mind.muted:
                    self.mind.muted, self.mind.shown = muted, -1  # перерисовать «сейчас»
                speaking = self.mind.speaker is not None and self.mind.speaker.speaking.is_set()
                heard = np.zeros_like(block) if muted or speaking else block  # свой голос — не в Whisper
                self.n += len(heard)
                self.mind.listen(heard)
                clock.at(self.n / self.rate)
                rms = float(np.sqrt(np.mean((heard / 32768.0) ** 2)))
                self.mind.view.level(rms, spectrum(heard, self.rate))
                self.mind.miss(len(block) / self.rate, rms >= VOICE_RMS)
                yield heard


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
        lambda: (None if life.days else legacy(life, HEAD)) or Words(dim, seed),
        fresh=lambda: Words(dim, seed),
    )
    longing = longing or life.grow("subconscious/longing", Longing, fresh=Longing)
    life.grow("subconscious/sleep", Sleep, fresh=Sleep)  # давление сна (ZEP-134)
    mind = Mind(source, eps, head, view, speaker, longing=longing, life=life, day=minutes * 60)
    heard = record.Listener(model, hear=mind.hear, speech=speech)
    life.begin(Path(session_dir).name)
    try:
        path = live(session_dir, seed, minutes, _Tap(mic, mind, mute), screen, heard)
        if speaker is not None:
            speaker.close()
    finally:  # как бы сессия ни кончилась — день в журнал, ночь (ZEP-120), запись (ZEP-125)
        longing.held = False  # объятие кончилось с сессией
        life.close_day()
        _journal(Path(session_dir).parent)
    return path


def _journal(root):
    """Журнал речи и бюджет — сами после сессии, из тех же session.json (один журнал, ZEP-139)."""
    try:
        journal.save(root)
    except (OSError, ValueError, KeyError) as e:
        logging.getLogger("maggot").warning("журнал сессий не обновлён: %s", e)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m runs.live")
    ap.add_argument("dir")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--minutes", type=float, default=20.0)
    ap.add_argument("--model", default=transcribe.LIVE_MODEL)
    ap.add_argument("--flat", action="store_true", help="прежний 2D-мир вместо 3D-комнаты")
    ap.add_argument("--quiet", action="store_true", help="не повторять слова вслух")
    ap.add_argument("--native", action="store_true", help="своё окно Rerun без кликов, не вкладка браузера")
    ap.add_argument("--no-game", action="store_true", help="без окна MuJoCo (3D-комната как игра, ZEP-126)")
    a = ap.parse_args(argv)
    a.dir = str(journal.fresh(a.dir))  # прошлую сессию не затираем (ZEP-131)
    print(f"сессия: {a.dir}", flush=True)
    left = journal.check_budget(Path(a.dir).parent, a.minutes)
    model = transcribe.load_model(a.model)
    life = Life.open(Path(a.dir).parent, a.seed)
    life.readonly = a.flat  # 2D-мир — прежний стенд, не его дом: жизнь только читается (Г5, ZEP-139)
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
        pulse = Pulse(life.parts["parent"], heads=life.parts)  # такт трёх голов, чувства на панели
        source = Room3D(a.seed, see, dreamer=life.get("subconscious/dreamer"), pulse=pulse)
        life.checkup = lambda life: checkup.run(life, see)  # УЗИ живого после ночи (ZEP-142)
    print(HINT, flush=True)
    keys = None
    if a.native:
        print("Enter в терминале — выключить или включить микрофон.", flush=True)
        keys = sys.stdin
    view, mute = Rerun(room=not a.flat, web=not a.native), Mute(keys)
    alarms(view, log_path(a.dir))  # сбой не молчит: окно и logs/live/<сессия>.log в git
    where, compute, why = transcribe.device()
    gl = os.environ.get("MUJOCO_GL", "glfw")
    logging.getLogger("maggot").info(
        "Whisper %s: %s %s (%s); глаза рисует %s", a.model, where, compute, why, gl
    )
    speaker = None if a.quiet else Speaker(life, a.seed, view)
    longing = life.get("subconscious/longing")
    source = source or Flat(a.seed, see)
    stop = threading.Event()  # выход: просим разговор закончить (ZEP-132)
    idle = threading.Event()  # разговор не идёт — ждать при выходе нечего
    idle.set()

    def run():
        screen = record.Screen() if a.native else _Blank()  # во вкладке сцена — в «Сейчас на сцене»
        mic = until(record.microphone(), stop)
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

    if not a.flat and not a.no_game:  # окно MuJoCo: двойной клик — те же point и hug (ZEP-126)
        source.game = Game(point, hug)

    def running():  # разговор во вкладке: пока идёт, idle снят (ZEP-132)
        idle.clear()
        try:
            run()
        finally:
            idle.set()

    try:
        if a.native:
            run()
        else:
            browser(view, running, point, hug, mute)
    finally:  # Ctrl+C или закрыли окно посреди сессии: прожитое не теряется (ZEP-125)
        stop.set()  # разговор допишет сессию сам, а не оборвётся (ZEP-132)
        if not idle.is_set():
            print("сохраняю сессию…", flush=True)
            finish(idle)  # ночь — только после последнего слова (ZEP-138)
        life.close_day()
    return 0


def finish(idle, wait=STOP_WAIT):
    """Дождаться, пока разговор допишет сессию (idle — threading.Event). Долго — тревога, но ждём дальше:
    ночь раньше последних слов положила бы их в закрытый день (карта, D11)."""
    if not idle.wait(wait):
        logging.getLogger("maggot").warning("разговор не кончился за %.0f с — жду, пока допишет", wait)
        idle.wait()


class _Blank:
    """Окно сцены для мамы не нужно, когда всё во вкладке браузера (matplotlib не живёт в чужом потоке)."""

    def show(self, *a):
        pass
