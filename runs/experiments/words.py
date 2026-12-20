"""Веха 2.2 «первые слова» = H4 (питч рождения, шаг 6, Г5, ZEP-78): python -m runs.run runs/words.json.

Сессии мамы — data/mother/*/ (session.json + grounded.json; запись, живой режим или телефон). В 3D
(ZEP-142, питч целостности, диск Г): зрение сида дозревает на дне 3D-комнаты, как при рождении жизни
(runs.live.life.room_sight); каждый эпизод сессии проигрывается в той же 3D-комнате, где шёл разговор
(runs.live.Room3D, тот же сид), фраза мамы в этом эпизоде — словами (понятие или сама форма слова).
Слово — грань в связке сознания (heads.binding.Words), учится фраза за фразой, сессии по порядку.
Зонд — сцены 3D-комнаты, которых Опарыш не видел: POOL сцен на понятие (runs.live.checkup.pool), со
своими сидами. Контроль — та же голова на перемешанных парах: фразы чужих эпизодов. Сессий нет — вехи
нет (печатает и выходит). Прежние 2D-сцены мира (worlds.postnatal.world) веха больше не берёт.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from heads.binding import Words
from milestones import thresholds as T
from milestones.seeds import aggregate
from milestones.stage2 import m2_2_words as m22
from runs import journal, tracking
from runs.config import ROOT, seeds_of
from runs.experiments.stage1 import plain
from runs.live import Room3D, checkup
from runs.live.life import SEEN_EVERY, room_sight
from worlds.postnatal.mother import align, record
from worlds.postnatal.mother.words import WORDS

POOL = 8  # невиданных сцен на понятие в зонде


def pairs(session_dir):
    """Пары сессии: [(эпизод, слова фразы)] по эпизодам, где мама что-то сказала."""
    _, eps = record.load(session_dir)
    said = {}
    for t in align.load(session_dir):
        if t.episode >= 0:
            said.setdefault(t.episode, []).append(t.concept or t.text)
    return [(eps[i], said[i]) for i in sorted(said)]


def sessions(root):
    """Папки сессий мамы с привязкой слов, по имени."""
    return sorted(p.parent for p in Path(root).glob("*/grounded.json"))


def replay(seed, eps, see, **room):
    """{эпизод: признак сцены} — эпизоды сессии в той же 3D-комнате, где шёл разговор (Room3D живого
    режима, тот же сид): глаза смотрят раз в SEEN_EVERY с, признак — среднее увиденного."""
    source = Room3D(seed, see, **room)
    blind = SimpleNamespace(room=lambda *a: None, mother=lambda *a: None)  # окна нет
    out = {}
    for ep in eps:
        for t in np.arange(ep.t0, ep.t1, SEEN_EVERY):
            source.show(ep, t, blind)
        out[ep.i] = source.vec(ep)
    if source.room is not None:
        source.room.close()
    return out


def sight(seed, **room):
    """Зрение сида в 3D-комнате: кадры (T, 64, 64) → признаки сцены (как runs.live.life.seeing)."""
    _, vision, scene = room_sight(seed, **room)
    return lambda frames: scene(vision.see(frames))


def words(seed, dirs, see, **room):
    """Веха 2.2 на одном сиде: dirs — сессии мамы, see — зрение (кадры → признаки), room — как у room3d.Room."""
    sessions = [pairs(d) for d in dirs]
    train = [(ep, w, k) for k, got in enumerate(sessions) for ep, w in got]
    seen = [replay(seed, [ep for ep, _ in got], see, **room) for got in sessions]
    scenes = [seen[k][ep.i] for ep, _, k in train]
    rng = np.random.default_rng(seed)
    said = [w for _, w, _ in train]
    head, control = Words(len(scenes[0]), seed), Words(len(scenes[0]), seed)
    for s, w, f in zip(scenes, said, [said[i] for i in rng.permutation(len(said))], strict=True):
        head.learn(w, s)
        control.learn(f, s)
    pool = {c: s.mean(1) for c, s in checkup.pool(seed + 1, see, POOL, **room).items()}
    res = m22.check(m22.trials(head.choose, pool, WORDS, rng), m22.trials(control.choose, pool, WORDS, rng))
    res.details["n"] = {"sessions": len(dirs), "pairs": len(train)}
    return res


def run(cfg, ck, log_path):
    dirs = sessions(Path(ROOT) / cfg.params.get("sessions", "data/mother"))
    if not dirs:
        print("2.2: сессий мамы нет (data/mother/*/grounded.json) — вехи нет", flush=True)
        return {}
    seeds = seeds_of(cfg)
    for seed in seeds:
        if not ck.done(f"{seed}/2.2"):
            room = cfg.params.get("room", {})
            res = words(seed, dirs, sight(seed, **room), **room)
            journal.append(log_path, cfg, seed, res.name, plain(res.metrics), res.passed)
            ck.finish(f"{seed}/2.2", res)
            print(f"seed {seed} 2.2: done", flush=True)
    per = [ck.result(f"{s}/2.2") for s in seeds]
    agg = aggregate(per)
    print(agg, flush=True)
    summary = {
        "2.2": {
            "passed": agg.passed,
            "metrics": plain(agg.metrics),
            "per_criterion": plain(agg.details.get("per_criterion", {})),
            "acc_pp": plain([r.details["acc_pp"] for r in per]),
            "n": per[0].details["n"],
            "thresholds": {"floor_pp": T.WORDS_FLOOR_PP, "acc_min_pp": T.WORDS_ACC_MIN_PP},
            # новые экземпляры (не условие успеха): у мира пока одна форма на понятие — не мерим
            "novel": {"min_pp": T.WORDS_NOVEL_MIN_PP, "acc_pp": None},
        }
    }
    if "results" in cfg.params:
        path = Path(ROOT) / cfg.params["results"]
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=1))
        tracking.artifact(path)
        print(f"→ {path}", flush=True)
    return {"2.2": agg.passed}
