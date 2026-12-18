"""Ствол на чужих данных: IntPhys 2019 (dev, веха 1.3 «как в статьях») и Physion в утробе.

    python experiments/external_eval.py [data_dir]   # в CI: job external; ~3 ГБ загрузки

Шаги:
  1. скачать и распаковать IntPhys dev (только кадры scene/ и status.json) и PhysionTrain-Dynamics;
  2. сжать до 16×16 в стиле утробы и закешировать (npz, несколько МБ);
  3. для 3 отложенных сидов: ствол из обычной утробы и ствол из утробы + Physion;
     IntPhys: удивление ролика = максимум сглаженной ошибки предсказания;
     относительная точность = доля четвёрок, где невозможные удивили сильнее возможных
     (сумма по парам, как в метрике IntPhys); абсолютная = AUC по всем роликам.
Итог печатается JSON-ом и пишется в results/external_eval.json.
"""
import json
import os
import subprocess
import sys
import urllib.request

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from milestones import m1_1_habituation as m11, m1_2_bateson as m12, m1_3_violation as m13, suite  # noqa: E402
from milestones.metrics import auc  # noqa: E402
from milestones.thresholds import HELDOUT_SEEDS  # noqa: E402
from trunk import Trunk, womb  # noqa: E402
from worlds import external  # noqa: E402

INTPHYS_DEV = "https://download-intphys.cognitive-ml.fr/dev.tar.gz"
PHYSION_TRAIN = "https://physics-benchmarking-neurips2021-dataset.s3.amazonaws.com/PhysionTrainMP4s.tar.gz"
BLOCKS = ("O1", "O2", "O3")


def fetch(url, dest, members=()):
    """Скачать tar.gz потоком и распаковать только нужное."""
    os.makedirs(dest, exist_ok=True)
    print("download", url, flush=True)
    cmd = f"curl -sSfL --retry 5 '{url}' | tar -xz -C '{dest}'"
    if members:
        cmd += " --wildcards " + " ".join(f"'{m}'" for m in members)
    subprocess.run(cmd, shell=True, check=True)


def intphys_cache(data):
    path = os.path.join(data, "intphys_dev16.npz")
    if os.path.exists(path):
        return dict(np.load(path, allow_pickle=True))
    raw = os.path.join(data, "intphys")
    if not os.path.isdir(raw):
        fetch(INTPHYS_DEV, raw, ["*/scene/*", "*status.json"])
    root = next(p for p, d, _ in os.walk(raw) if "O1" in d)
    rng = np.random.default_rng(0)
    clips, labels, keys = [], [], []
    for b in BLOCKS:
        movies = external.intphys_movies(root, b)
        print(b, len(movies), "movies", flush=True)
        for scene, movie, d in movies:
            c, possible = external.intphys_load(d, rng)
            if possible is None:
                print("no is_possible in", d, os.listdir(d), flush=True)
                continue
            clips.append(c); labels.append(bool(possible)); keys.append(f"{b}/{scene}/{movie}")
    out = {"clips": np.array(clips, dtype=object), "possible": np.array(labels), "keys": np.array(keys)}
    np.savez_compressed(path, **out)
    return out


def physion_cache(data, n=600):
    path = os.path.join(data, "physion_train16.npz")
    if os.path.exists(path):
        return list(np.load(path)["clips"])
    raw = os.path.join(data, "physion")
    if not os.path.isdir(raw):
        fetch(PHYSION_TRAIN, raw)
    clips = external.physion_clips(raw, n, np.random.default_rng(0))
    print("physion clips", len(clips), flush=True)
    np.savez_compressed(path, clips=np.array(clips, np.float32))
    return clips


def surprise(trunk, clip):
    was, trunk.learning = trunk.learning, False
    try:
        trunk.reset()
        e = np.array([trunk.step(f) for f in clip])[2:]
    finally:
        trunk.learning = was
        trunk.reset()
    return float(np.convolve(e, np.ones(3) / 3, mode="valid").max())


def intphys_scores(trunk, ip):
    s = np.array([surprise(trunk, c) for c in ip["clips"]])
    poss, keys = ip["possible"], ip["keys"]
    out = {}
    for b in BLOCKS + ("all",):
        m = np.array([k.startswith(b) for k in keys]) if b != "all" else np.ones(len(keys), bool)
        scenes = {}
        for k, si, p in zip(keys[m], s[m], poss[m]):
            scenes.setdefault(k.rsplit("/", 1)[0], []).append((si, p))
        rel = [np.sum([x for x, p in q if not p]) > np.sum([x for x, p in q if p])
               for q in scenes.values() if sum(p for _, p in q) == 2 and len(q) == 4]
        out[b] = {"relative_acc_pp": float(np.mean(rel) * 100) if rel else None, "n_quadruplets": len(rel),
                  "absolute_auc": auc(s[m], ~poss[m]) if (~poss[m]).any() and poss[m].any() else None}
    return out


def main(data):
    ip = intphys_cache(data)
    ph = physion_cache(data)
    res = {"intphys_movies": int(len(ip["keys"])), "physion_clips": len(ph)}
    for variant in ("womb", "womb+physion"):
        trunks = {}
        for seed in HELDOUT_SEEDS:
            clips = womb.womb_clips(seed) + (ph if variant != "womb" else [])
            trunks[seed] = Trunk(seed).fit(clips)
        res[variant] = {"intphys_dev": {s: intphys_scores(t, ip) for s, t in trunks.items()}}
        mk = lambda s: __import__("copy").deepcopy(trunks[s])  # noqa: E731
        for name, check, kw in [("1.1", m11.check, dict(make_model=mk)), ("1.2", m12.check, dict(make_encoder=mk)),
                                ("1.3", m13.check, dict(make_model=mk))]:
            r = suite.run(check, **kw)
            res[variant][name] = {"passed": r.passed, "metrics": {k: list(map(float, v)) for k, v in r.metrics.items()}}
        print(variant, json.dumps(res[variant], ensure_ascii=False), flush=True)
    path = os.path.join(os.path.dirname(__file__), "..", "results", "external_eval.json")
    with open(path, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("RESULT", json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "data"))
