"""Живой разговор с окном (ZEP-92): python -m runs.live data/mother/s001 --seed 1001 --minutes 20.

Решение Zephyr 19.12: отдельный запуск в runs, мир (worlds) остаётся без модели. Живой режим мамы
(worlds.postnatal.mother: сцены, микрофон, Whisper фраза за фразой, сессия того же вида) плюс то, что
Опарыш делает в этот миг: зрение сида (2.3) смотрит сцену эпизода, слово — грань в связке сознания
(heads.binding.Words) учится на каждой фразе. Окно — Rerun (rerun.io, живой просмотрщик):
  сцена   — кадры, которые он видит;
  услышал — слова мамы и к какому эпизоду они легли;
  ждёт    — какие из 22 слов он ждёт к этой сцене (столбики);
  связь/<слово> — вероятность верного слова среди 22 к сцене, когда мама его назвала: растёт — учится.
Голова слов живёт между сессиями: data/mother/words_head.pkl (data/ не в git).
"""

import argparse
import pickle
import sys
import threading
from itertools import pairwise
from pathlib import Path

import numpy as np

from heads.binding import TAU, Words
from runs.experiments.vision import grown
from worlds.postnatal import world
from worlds.postnatal.mother import align, journal, record, schedule, transcribe
from worlds.postnatal.mother.__main__ import live
from worlds.postnatal.mother.words import WORDS, concept, tokenize

HEAD = "words_head.pkl"  # голова слов рядом с сессиями


HINT = "Говори про предмет на экране, как с малышом. Enter в терминале — выключить или включить микрофон."
BIG = 4  # во сколько раз увеличить кадр 64×64, чтобы его было видно
BANDS = 32  # полос спектра голоса


class Rerun:
    """Окно Rerun (ZEP-95): четыре понятные панели, всё на шкале «сессия» в секундах."""

    def __init__(self, name="maggot"):
        import rerun as rr  # noqa: PLC0415 — ставится у того, кто говорит (requirements-mother.txt)
        import rerun.blueprint as rrb  # noqa: PLC0415

        self.rr = rr
        rr.init(name, spawn=True)
        rr.send_blueprint(
            rrb.Blueprint(
                rrb.Grid(
                    rrb.TextDocumentView(origin="сейчас", name="Сейчас на сцене"),
                    rrb.Spatial2DView(origin="сцена", name="Что видят его глаза (64×64)"),
                    rrb.Vertical(
                        rrb.BarChartView(origin="спектр", name="Он слышит: спектр твоего голоса"),
                        rrb.TimeSeriesView(origin="голос", name="Твой голос: громкость"),
                        rrb.TextLogView(origin="услышал", name="Ты сказал"),
                    ),
                    rrb.Vertical(
                        rrb.TextDocumentView(origin="ждёт", name="Какое слово он ждёт"),
                        rrb.TimeSeriesView(origin="связь", name="Связь слово ↔ предмет"),
                    ),
                ),
                collapse_panels=True,
            )
        )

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


class Mind:
    """Что Опарыш делает во время разговора: смотрит эпизод, слышит слово, учит связь."""

    def __init__(self, seed, episodes, see, head, view):
        self.seed, self.eps, self.see, self.head, self.view = seed, episodes, see, head, view
        self.cache, self.shown, self.muted = {}, -1, False

    def _scene(self, ep):
        if ep.i not in self.cache:
            frames = world.scene(ep, seed=self.seed * 100 + ep.i).sharp  # глаза сознания 64×64 (ZEP-96)
            self.cache = {ep.i: (frames, self.see(frames).mean(0))}  # держим только текущий эпизод
        return self.cache[ep.i]

    def tick(self, t):
        """Блок микрофона: показать кадр сцены, которую он видит сейчас."""
        ep = schedule.at(self.eps, t)
        if ep is None:
            return
        frames, x = self._scene(ep)
        self.view.at(t)
        self.view.scene(frames[min(len(frames) - 1, int((t - ep.t0) * world.FPS))])
        if ep.i != self.shown:
            self.shown = ep.i
            self.view.now(ep.caption().replace(":", ""), self.muted)
            self.view.expects(probs(self.head, x))

    def hear(self, word):
        """Слово мамы: к эпизоду (с задержкой взгляда), учит связь, показывает, что ждёт."""
        t = max((word.t0 + word.t1) / 2 - align.LAG, 0.0)
        ep = schedule.at(self.eps, t)
        self.view.at(t)
        self.view.heard(f"«{word.text}» — про {ep.caption() if ep else 'вне сцены'}")
        if ep is None:
            return
        _, x = self._scene(ep)
        said = [concept(w) or w for w in tokenize(word.text)]
        self.head.learn(said, x)
        p = probs(self.head, x)
        self.view.expects(p)
        for w in said:
            if w in WORDS:
                self.view.bond(w, float(p[WORDS.index(w)]))


class _Tap:
    """Микрофон с подсмотром: каждый блок — ещё и такт для Mind (время по сэмплам, как в записи)."""

    def __init__(self, mic, mind, mute=None, rate=record.RATE):
        self.mic, self.mind, self.mute, self.rate, self.n = mic, mind, mute, rate, 0

    def __iter__(self):
        for block in self.mic:
            muted = self.mute is not None and self.mute.on
            if muted != self.mind.muted:
                self.mind.muted, self.mind.shown = muted, -1  # перерисовать «сейчас»
            heard = np.zeros_like(block) if muted else block
            self.n += len(heard)
            self.mind.tick(self.n / self.rate)
            self.mind.view.level(float(np.sqrt(np.mean((heard / 32768.0) ** 2))), spectrum(heard, self.rate))
            yield heard


def load_head(root, dim, seed):
    path = Path(root) / HEAD
    return pickle.loads(path.read_bytes()) if path.exists() else Words(dim, seed)


def talk(session_dir, seed, minutes, mic, screen, model, view, see, speech=record.silero, mute=None):
    """Живая сессия с окном; голова слов загружается и сохраняется рядом с сессиями."""
    root = Path(session_dir).parent
    eps = schedule.make(seed, minutes)
    probe = see(world.scene(eps[0], seed=seed * 100).sharp).mean(0)
    mind = Mind(seed, eps, see, load_head(root, len(probe), seed), view)
    heard = record.Listener(model, hear=mind.hear, speech=speech)
    path = live(session_dir, seed, minutes, _Tap(mic, mind, mute), screen, heard)
    root.mkdir(parents=True, exist_ok=True)
    (root / HEAD).write_bytes(pickle.dumps(mind.head))
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m runs.live")
    ap.add_argument("dir")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--minutes", type=float, default=20.0)
    ap.add_argument("--model", default=transcribe.LIVE_MODEL)
    a = ap.parse_args(argv)
    left = journal.check_budget(Path(a.dir).parent, a.minutes)
    see = grown(a.seed).see
    model = transcribe.load_model(a.model)
    print(HINT, flush=True)
    view, mute = Rerun(), Mute()
    talk(a.dir, a.seed, a.minutes, record.microphone(), record.Screen(), model, view, see, mute=mute)
    print(f"{a.dir}: живая сессия с окном сохранена, бюджета останется {left:.2f} ч")
    return 0


if __name__ == "__main__":
    sys.exit(main())
