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
Голова слов живёт между сессиями: data/mother/words_head.pkl (data/ не в git).
Отвечает голосом (ZEP-113): узнал одно из 22 слов — повторяет его своим трактом, как в вехе 2.8
(навык сознания heads.consciousness.Voice, тракт worlds.room3d.voice), в колонки; цель — сам звук
слова мамы из микрофона. Пока он говорит, микрофон молчит (себя он слышит своим ухом, а не Whisper).
Карта «поза → звук» живёт между сессиями: data/mother/voice_memory.pkl; повторы её пополняют.
"""

import argparse
import pickle
import queue
import sys
import threading
from itertools import pairwise
from pathlib import Path

import numpy as np

from heads.binding import TAU, Words
from heads.consciousness import Voice, distance
from runs.experiments.vision import grown
from worlds.postnatal import world
from worlds.postnatal.mother import align, journal, record, schedule, transcribe
from worlds.postnatal.mother.__main__ import live
from worlds.postnatal.mother.words import WORDS, concept, tokenize
from worlds.room3d import body as toddler
from worlds.room3d import meadow, scans
from worlds.room3d import room as room3d
from worlds.room3d import voice as tract

HEAD = "words_head.pkl"  # голова слов рядом с сессиями
VOICE_MEMORY = "voice_memory.pkl"  # карта «поза → звук» рядом с сессиями (ZEP-113)
BABBLE = 150  # слов лепета перед первой сессией, как в вехе 2.8 (VOICE_BABBLE)
TRIES = 4  # проб подстройки на слух на слово (VOICE_TRIES)
RECENT = 30.0  # с звука мамы, из которых берётся слово для повтора


HINT = "Говори про предмет на экране, как с малышом. Enter в терминале — выключить или включить микрофон."
BIG = 4  # во сколько раз увеличить кадр 64×64, чтобы его было видно
BANDS = 32  # полос спектра голоса
FOVY = 60.0  # угол зрения глаза по вертикали, градусы (worlds/room3d: camera fovy)


class Rerun:
    """Окно Rerun (ZEP-95): четыре понятные панели, всё на шкале «сессия» в секундах."""

    def __init__(self, name="maggot", room=False):
        import rerun as rr  # noqa: PLC0415 — ставится у того, кто говорит (группа mother)
        import rerun.blueprint as rrb  # noqa: PLC0415

        self.rr = rr
        rr.init(name, spawn=True)
        rr.send_blueprint(
            rrb.Blueprint(
                rrb.Grid(
                    rrb.TextDocumentView(origin="сейчас", name="Сейчас на сцене"),
                    self._eyes(rrb)
                    if room
                    else rrb.Spatial2DView(origin="сцена", name="Что видят его глаза (64×64)"),
                    rrb.Vertical(
                        rrb.BarChartView(origin="спектр", name="Он слышит: спектр твоего голоса"),
                        rrb.TimeSeriesView(origin="голос", name="Твой голос: громкость"),
                        rrb.TextLogView(origin="услышал", name="Ты сказал"),
                        rrb.TextLogView(origin="повторил", name="Он повторил"),
                    ),
                    rrb.Vertical(
                        rrb.TextDocumentView(origin="ждёт", name="Какое слово он ждёт"),
                        rrb.TimeSeriesView(origin="связь", name="Связь слово ↔ предмет"),
                    ),
                ),
                collapse_panels=True,
            )
        )

        if room:
            rr.log("комната", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
            rr.log(
                "комната/пол", rr.Boxes3D(half_sizes=[[1.5, 1.5, 0.001]], colors=[[90, 140, 70]]), static=True
            )

    @staticmethod
    def _eyes(rrb):
        """Панель 3D (ZEP-100): левый и правый глаз сверху, сцена сбоку с лучом взгляда снизу."""
        return rrb.Vertical(
            rrb.Horizontal(
                rrb.Spatial2DView(origin="комната/левый", name="Левый глаз"),
                rrb.Spatial2DView(origin="комната/правый", name="Правый глаз"),
            ),
            rrb.Spatial3DView(origin="комната", name="Сбоку: куда он смотрит"),
        )

    def room(self, eyes, poses, origin, point, things):
        """Оба глаза (кадр в своей позе — rr.Pinhole), луч взгляда (rr.Arrows3D) и предметы."""
        rr = self.rr
        h, w = eyes.shape[1:3]
        f = h / 2 / np.tan(np.radians(FOVY) / 2)
        for side, img, (pos, mat) in zip(("левый", "правый"), eyes, poses, strict=True):
            rr.log(f"комната/{side}", rr.Transform3D(translation=pos, mat3x3=mat))
            pin = rr.Pinhole(focal_length=f, width=w, height=h, camera_xyz=rr.ViewCoordinates.RUB)
            rr.log(f"комната/{side}", pin, rr.Image(img))
        rr.log(
            "комната/взгляд", rr.Arrows3D(origins=[origin], vectors=[point - origin], colors=[[255, 200, 0]])
        )
        rr.log("комната/предметы", rr.Points3D(list(things.values()), labels=list(things), radii=0.04))

    def at(self, t):
        self.rr.set_time("сессия", duration=t)

    def now(self, caption, muted):
        mic = "🔇 микрофон выключен" if muted else "🎙️ микрофон слушает"
        text = f"# {caption}\n\n{mic}\n\n{HINT}"
        self.rr.log("сейчас", self.rr.TextDocument(text, media_type="text/markdown"))

    def scene(self, frame):
        big = np.kron(np.clip(frame, 0, 1), np.ones((BIG, BIG)))
        self.rr.log("сцена", self.rr.Image((big * 255).astype(np.uint8)))

    def level(self, rms, bands):
        self.rr.log("голос", self.rr.Scalars(rms))
        self.rr.log("спектр", self.rr.BarChart(bands))

    def heard(self, text):
        self.rr.log("услышал", self.rr.TextLog(text))

    def said(self, text):
        self.rr.log("повторил", self.rr.TextLog(text))

    def expects(self, probs):
        top = np.argsort(probs)[::-1][:3]
        text = "\n".join(f"- **{WORDS[i]}** — {probs[i] * 100:.0f} %" for i in top)
        self.rr.log(
            "ждёт",
            self.rr.TextDocument(f"{text}\n\nСлучайно: {100 / len(WORDS):.0f} %", media_type="text/markdown"),
        )

    def bond(self, word, p):
        self.rr.log(f"связь/{word}", self.rr.Scalars(p))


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

    def __init__(self, seed, see, **room):
        self.seed, self.see, self.room_kw = seed, see, room
        self.room, self.ep, self.seen = None, None, {}  # seen: эпизод → (сумма признаков, кадров)

    def _start(self, ep):
        if self.room is not None:
            self.room.close()
        self.room, self.ep = room3d.Room(ep.concepts, seed=self.seed * 100 + ep.i, **self.room_kw), ep.i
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
            room.look(room.where(ep.concepts[0]))  # глаза следят за первым понятием
        eyes = self._see(room.eyes())
        poses, origin, point = room.gaze()
        view.room(eyes, poses, origin, point, {n: room.where(n) for n in ep.concepts})


def _play(sound, rate):
    """В колонки и дождаться конца (sounddevice из группы mother)."""
    record.sounddevice.play(sound, rate)
    record.sounddevice.wait()


class Speaker:
    """Повтор вслух (ZEP-113): слово мамы → повтор своим трактом с подстройкой на слух → колонки.

    Трактом говорит в своём потоке: синтез ~1 с на пробу, а микрофон ждать не может."""

    def __init__(self, root, seed, view, play=_play, babble=BABBLE):
        self.path, self.view, self.play = Path(root) / VOICE_MEMORY, view, play
        self.rng = np.random.default_rng(seed * 100 + 81)
        self.speaking, self.jobs = threading.Event(), queue.Queue()
        if self.path.exists():
            self.skill = pickle.loads(self.path.read_bytes())
        else:
            print(f"лепет: {babble} слов своим трактом (один раз, ~{babble // 60 + 1} мин)…", flush=True)
            self.skill = Voice()
            for _ in range(babble):
                poses = tract.babble(self.rng)
                self.skill.babbled(poses, tract.hear(poses))
        threading.Thread(target=self._work, daemon=True).start()

    def say(self, word, audio, rate):
        """Повторить слово word по его звуку audio (int16 или float, rate Гц)."""
        self.jobs.put((word, np.asarray(audio, float), rate))

    def _work(self):
        while True:
            word, audio, rate = self.jobs.get()
            target = tract.ear(audio, rate)
            poses, heard, first = self.skill.repeat(target, tract.hear, tract.nudge, self.rng, TRIES)
            self.skill.babbled(poses, heard)  # свой повтор — тоже в карту: через сессии ближе
            self.speaking.set()
            self.play(tract.say(poses), tract.SR)
            self.speaking.clear()
            d = distance(heard, target)
            self.view.said(f"«{word}» — криво-косо: {d:.2f} до твоего (с первой попытки {first:.2f})")
            self.jobs.task_done()

    def close(self):
        """Договорить очередь и сохранить карту."""
        self.jobs.join()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_bytes(pickle.dumps(self.skill))


class Mind:
    """Что Опарыш делает во время разговора: смотрит эпизод, слышит слово, учит связь, повторяет."""

    def __init__(self, source, episodes, head, view, speaker=None, rate=record.RATE):
        self.source, self.eps, self.head, self.view = source, episodes, head, view
        self.shown, self.muted = -1, False
        self.speaker, self.rate, self.sound, self.start = speaker, rate, [], 0  # звук мамы за RECENT с

    def listen(self, block):
        """Блок микрофона — в память уха (последние RECENT с)."""
        self.sound.append(block)
        while len(self.sound) > 1 and sum(map(len, self.sound)) - len(self.sound[0]) >= RECENT * self.rate:
            self.start += len(self.sound.pop(0))

    def clip(self, t0, t1):
        """Звук мамы между t0 и t1 с сессии (что ещё в памяти)."""
        audio = np.concatenate(self.sound) if self.sound else np.zeros(0)
        a, b = (max(int(t * self.rate) - self.start, 0) for t in (t0, t1))
        return audio[a:b]

    def tick(self, t):
        """Блок микрофона: показать кадр сцены, которую он видит сейчас."""
        ep = schedule.at(self.eps, t)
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
        self.head.learn(said, x)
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
            self.mind.view.level(float(np.sqrt(np.mean((heard / 32768.0) ** 2))), spectrum(heard, self.rate))
            yield heard


def load_head(root, dim, seed):
    path = Path(root) / HEAD
    return pickle.loads(path.read_bytes()) if path.exists() else Words(dim, seed)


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
):
    """Живая сессия с окном; голова слов загружается и сохраняется рядом с сессиями.

    source — откуда сцена: Flat (2D-мир, по умолчанию здесь) или Room3D (3D-комната).
    speaker — повтор вслух (Speaker, ZEP-113); без него молчит.
    """
    root = Path(session_dir).parent
    eps = schedule.make(seed, minutes)
    source = source or Flat(seed, see)
    mind = Mind(source, eps, load_head(root, len(source.vec(eps[0])), seed), view, speaker)
    heard = record.Listener(model, hear=mind.hear, speech=speech)
    path = live(session_dir, seed, minutes, _Tap(mic, mind, mute), screen, heard)
    root.mkdir(parents=True, exist_ok=True)
    (root / HEAD).write_bytes(pickle.dumps(mind.head))
    if speaker is not None:
        speaker.close()
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m runs.live")
    ap.add_argument("dir")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--minutes", type=float, default=20.0)
    ap.add_argument("--model", default=transcribe.LIVE_MODEL)
    ap.add_argument("--flat", action="store_true", help="прежний 2D-мир вместо 3D-комнаты")
    ap.add_argument("--quiet", action="store_true", help="не повторять слова вслух")
    a = ap.parse_args(argv)
    left = journal.check_budget(Path(a.dir).parent, a.minutes)
    see = grown(a.seed).see
    model = transcribe.load_model(a.model)
    source = None
    if not a.flat:
        print("модели комнаты (один раз качаются)…", flush=True)
        fetch_room()
        source = Room3D(a.seed, see)
    print(HINT, flush=True)
    view, mute = Rerun(room=not a.flat), Mute()
    speaker = None if a.quiet else Speaker(Path(a.dir).parent, a.seed, view)
    mic, screen = record.microphone(), record.Screen()
    talk(a.dir, a.seed, a.minutes, mic, screen, model, view, see, mute=mute, source=source, speaker=speaker)
    print(f"{a.dir}: живая сессия с окном сохранена, бюджета останется {left:.2f} ч")
    return 0


if __name__ == "__main__":
    sys.exit(main())
