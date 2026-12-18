"""УЗИ: срезы ствола на неделях срока.

Ствол растёт одним путём — trunk.gestation.gestate (ZEP-37), тем же, что и для вех;
УЗИ только смотрит на неделях календаря.

Срез только читает ствол (learning=False), веса не меняются; это проверяет тест.
На срезе:
  * зонды (ultrasound/probes.py): что / физика (по удивлению) / предвидение, точность на отложенных;
  * ошибка ожидания кадра на отложенных клипах утробы (чем ниже, тем лучше ожидает);
  * удивление: ошибка на невозможном событии / на возможном в кадрах события (1.3);
  * зонды ума (ultrasound/mind.py, ZEP-45): любопытство SEEKING (привыкание и
    восстановление к новому), рабочая память такта (объём, удержание фокуса),
    ожидание удара сердца;
  * «картинка УЗИ»: словарь элемента различения W и проекция состояний.
"""

import hashlib

import numpy as np

from trunk import seeking
from ultrasound import mind
from ultrasound.probes import features, probe_sets, ridge_probe, rollout, surprise
from worlds import scenes
from worlds.prenatal import womb

FEATURES = {"states": features, "rollout": rollout, "surprise": surprise}  # вид признака зонда


def fingerprint(trunk):
    """Отпечаток всех медленных весов ствола."""
    h = hashlib.sha256()
    for a in (trunk.space.W, trunk.where.W, *trunk.time.p.values(), trunk.r_mean):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def scan_sets(seed, n_per_class=60, n_heldout=40, n_voe=30, n_heart=20):
    """Все стимулы одного обследования (одни и те же для всех недель)."""
    rng = np.random.default_rng(80_000 + seed)
    held = womb.womb_env_clips(rng, n_heldout // 2) + scenes.voe_possible_clips(rng, n_heldout // 2)
    kinds = ("through_wall", "vanish", "teleport")
    voe = [scenes.voe_pair(kinds[i % 3], rng) for i in range(n_voe)]
    return {
        "probes": probe_sets(seed, n_per_class),
        "heldout": held,
        "voe": voe,
        "heart": mind.heart_clips(seed, n_heart),
    }


def scan(trunk, sets):
    """Срез одной недели. Ствол не меняется."""
    out = {"probes": {}}
    for name, (clips, y, k, kind) in sets["probes"].items():
        X = np.array([FEATURES[kind](trunk, c) for c in clips])
        out["probes"][name] = ridge_probe(X, y, k)
    out["pred_err"] = float(np.mean([trunk.errors(c)[1:].mean() for c in sets["heldout"]]))
    imp, pos = [], []
    for a, b, ev in sets["voe"]:
        pos.append(trunk.errors(a)[ev : ev + 2].mean())
        imp.append(trunk.errors(b)[ev : ev + 2].mean())
    out["surprise"] = float(np.mean(imp) / (np.mean(pos) + 1e-12))
    # влечение SEEKING на отложенной утробе, свежее, с τ этой недели (ZEP-36)
    tau = trunk.tau(sets["heldout"])
    out["seeking"] = seeking.look(trunk, sets["heldout"], tau=tau)
    # зонды ума (ZEP-45): тем же свежим влечением с τ этой недели
    out["curiosity"] = mind.curiosity(trunk, sets["voe"], tau)
    out["memory"] = mind.memory(trunk, sets["heldout"], sets["voe"], tau)
    out["heart"] = mind.heart(trunk, sets["heart"])
    return out


def picture(trunk, sets, n=40):
    """Что показать на картинке: словарь W (8×8 атомов 16×16) и состояния «что» по источникам."""
    clips, y, *_ = sets["probes"]["что"]
    pick = np.concatenate([np.flatnonzero(y == c)[:n] for c in range(4)])
    X = np.array([features(trunk, clips[i])[:64] for i in pick])
    return {"atoms": trunk.space.W.T.reshape(-1, 16, 16).copy(), "states": X, "labels": y[pick]}
