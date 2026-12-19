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
from pathlib import Path

import numpy as np

from heads.binding import TAU, Words
from runs.experiments.vision import grown
from worlds.postnatal import world
from worlds.postnatal.mother import align, journal, record, schedule, transcribe
from worlds.postnatal.mother.__main__ import live
from worlds.postnatal.mother.words import WORDS, concept, tokenize

HEAD = "words_head.pkl"  # голова слов рядом с сессиями


class Rerun:
    """Окно Rerun: все записи идут на шкалу «сессия» в секундах."""

    def __init__(self, name="maggot"):
        import rerun as rr  # noqa: PLC0415 — ставится у того, кто говорит (requirements-mother.txt)

        self.rr = rr
        rr.init(name, spawn=True)

    def at(self, t):
        self.rr.set_time("сессия", duration=t)

    def scene(self, frame):
        self.rr.log("сцена", self.rr.Image((np.clip(frame, 0, 1) * 255).astype(np.uint8)))

    def heard(self, text):
        self.rr.log("услышал", self.rr.TextLog(text))

    def expects(self, probs):
        self.rr.log("ждёт", self.rr.BarChart(probs))

    def bond(self, word, p):
        self.rr.log(f"связь/{word}", self.rr.Scalars(p))


def probs(head, scene):
    """Вероятности 22 слов к сцене (softmax сходства с температурой головы); незнакомые — сходство 0."""
    s = np.array([head.match(w, [scene])[0] for w in WORDS]) / TAU
    e = np.exp(s - s.max())
    return e / e.sum()


class Mind:
    """Что Опарыш делает во время разговора: смотрит эпизод, слышит слово, учит связь."""

    def __init__(self, seed, episodes, see, head, view):
        self.seed, self.eps, self.see, self.head, self.view = seed, episodes, see, head, view
        self.cache, self.shown = {}, -1

    def _scene(self, ep):
        if ep.i not in self.cache:
            frames = world.scene(ep, seed=self.seed * 100 + ep.i).frames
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
            self.view.expects(probs(self.head, x))

    def hear(self, word):
        """Слово мамы: к эпизоду (с задержкой взгляда), учит связь, показывает, что ждёт."""
        t = max((word.t0 + word.t1) / 2 - align.LAG, 0.0)
        ep = schedule.at(self.eps, t)
        self.view.at(t)
        self.view.heard(f"{word.text} → {ep.caption() if ep else 'вне сцены'}")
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

    def __init__(self, mic, mind, rate=record.RATE):
        self.mic, self.mind, self.rate, self.n = mic, mind, rate, 0

    def __iter__(self):
        for block in self.mic:
            self.n += len(block)
            self.mind.tick(self.n / self.rate)
            yield block


def load_head(root, dim, seed):
    path = Path(root) / HEAD
    return pickle.loads(path.read_bytes()) if path.exists() else Words(dim, seed)


def talk(session_dir, seed, minutes, mic, screen, model, view, see, speech=record.silero):
    """Живая сессия с окном; голова слов загружается и сохраняется рядом с сессиями."""
    root = Path(session_dir).parent
    eps = schedule.make(seed, minutes)
    probe = see(world.scene(eps[0], seed=seed * 100).frames).mean(0)
    mind = Mind(seed, eps, see, load_head(root, len(probe), seed), view)
    heard = record.Listener(model, hear=mind.hear, speech=speech)
    path = live(session_dir, seed, minutes, _Tap(mic, mind), screen, heard)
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
    talk(a.dir, a.seed, a.minutes, record.microphone(), record.Screen(), model, Rerun(), see)
    print(f"{a.dir}: живая сессия с окном сохранена, бюджета останется {left:.2f} ч")
    return 0


if __name__ == "__main__":
    sys.exit(main())
