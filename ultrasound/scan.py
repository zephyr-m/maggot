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
  * спинной мозг глазами ствола (ZEP-44) на клипах с толчком извне, прожитых тем же
    спинным мозгом плода (spine.reflex.fetal_arc): «чужое» — во сколько раз ошибка ожидания
    ощущений на такте толчка выше обычной (ствол отличает толчок от своего движения),
    и доля толчков, где ствол увидел рефлекс < «больно» < диалог, с латентностями (ZEP-56);
  * «картинка УЗИ»: словарь элемента различения W и проекция состояний.
"""

import hashlib

import numpy as np

from spine.reflex import FELT, fetal_arc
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


def scan_sets(seed, n_per_class=60, n_heldout=40, n_voe=30, n_heart=20, n_push=40):
    """Все стимулы одного обследования (одни и те же для всех недель)."""
    rng = np.random.default_rng(80_000 + seed)
    held = womb.womb_env_clips(rng, n_heldout // 2) + scenes.voe_possible_clips(rng, n_heldout // 2)
    kinds = ("through_wall", "vanish", "teleport")
    voe = [scenes.voe_pair(kinds[i % 3], rng) for i in range(n_voe)]
    push = womb.womb_env_clips(rng, n_push, loop=fetal_arc(seed), push_rate=1.0)
    push = [c for c in push if c.felt[:, FELT.index("reflex")].any()]  # толчок на ходу гасит своё движение
    return {
        "probes": probe_sets(seed, n_per_class),
        "heldout": held,
        "voe": voe,
        "heart": mind.heart_clips(seed, n_heart),
        "push": push,
    }


def felt_scan(trunk, clips):
    """Спинной мозг глазами ствола на клипах с толчком. Ствол не меняется.

    foreign — во сколько порядков (log10) средняя ошибка ожидания ощущений на такте толчка
    (первый рефлекс) выше средней по клипам медианы этой ошибки (своё движение): > 0 —
    толчок для ствола «не я»; растёт, пока ствол учится ждать своё движение;
    order — доля клипов, где ствол увидел первый рефлекс < первое «больно» < первый диалог;
    reflex, hurt — сколько раз на клип ствол увидел рефлекс и «больно»;
    lat_hurt, lat_dialog_nest — тактов от первого рефлекса до первого «больно» и до первого
    диалога (ZEP-56). Головы «сознание» до почкования (ZEP-17) нет: третье время даёт
    гнездо диалога в spine/, отсюда «_nest» в имени."""
    at, usual, order, seen, lat = [], [], [], [], []
    with trunk.frozen():
        for c in clips:
            trunk.reset()
            trunk.region = womb.source_of(c)
            for x in zip(c, womb.body_of(c), womb.felt_of(c), strict=True):
                trunk.step(*x)
            felts = np.array(trunk.felts)
            seen.append(felts[:, :2].sum(0))
            first = [int(np.flatnonzero(f)[0]) if f.any() else -1 for f in felts[:, :3].T]
            be = np.array(trunk.body_errs)  # be[t − 1] — ошибка ощущений на кадре t
            at.append(be[first[0] - 1])
            usual.append(np.median(be))
            order.append(0 < first[0] < first[1] < first[2])
            lat.append(np.subtract(first[1:], first[0]))
    foreign = np.log10(np.mean(at) / (np.mean(usual) + 1e-12))
    reflex, hurt = np.mean(seen, 0)
    lat_hurt, lat_dialog = np.mean(lat, 0)
    return {
        "foreign": float(foreign),
        "order": float(np.mean(order)),
        "reflex": float(reflex),
        "hurt": float(hurt),
        "lat_hurt": float(lat_hurt),
        "lat_dialog_nest": float(lat_dialog),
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
    out["reflex"] = felt_scan(trunk, sets["push"])  # спинной мозг (ZEP-44)
    return out


def picture(trunk, sets, n=40):
    """Что показать на картинке: словарь W (8×8 атомов 16×16) и состояния «что» по источникам."""
    clips, y, *_ = sets["probes"]["что"]
    pick = np.concatenate([np.flatnonzero(y == c)[:n] for c in range(4)])
    X = np.array([features(trunk, clips[i])[:64] for i in pick])
    return {"atoms": trunk.space.W.T.reshape(-1, 16, 16).copy(), "states": X, "labels": y[pick]}
