"""УЗИ: растим ствол в утробе по неделям срока и на каждой неделе снимаем срез.

Срок (spec/mental_age.md, GESTATION): неделя 0 = зачатие (инициализация ствола),
38 нед = рождение. Доза утробы растёт со сроком линейно: к неделе w ствол прожил
w/38 полной жизни в утробе (эпох обучения Trunk.fit). Пространственный и временной
элементы растут вместе, кусками, а не по очереди.

Срез только читает ствол (learning=False), веса не меняются; это проверяет тест.
На срезе:
  * зонды (ultrasound/probes.py): что / физика / предвидение, точность на отложенных;
  * ошибка ожидания кадра на отложенных клипах утробы (чем ниже, тем лучше ожидает);
  * удивление: ошибка на невозможном событии / на возможном в кадрах события (1.3);
  * «картинка УЗИ»: словарь элемента различения W и проекция состояний.
"""
import copy
import hashlib

import numpy as np

from milestones import stimuli
from trunk import Trunk, womb
from ultrasound.probes import features, probe_sets, ridge_probe, rollout

BIRTH = 38
WEEKS = (0, 4, 8, 12, 16, 20, 24, 27, 30, 32, 34, 36, 38)
FULL_SPACE, FULL_TIME = 30, 60          # полная доза утробы, как в Trunk.fit


def dose(week, birth=BIRTH):
    """(эпохи пространства, эпохи времени), прожитые к неделе week."""
    f = min(max(week, 0), birth) / birth
    return round(FULL_SPACE * f), round(FULL_TIME * f)


def grow(seed, clips, weeks=WEEKS, birth=BIRTH):
    """Растить ствол по неделям; отдаёт (неделя, копия ствола) на каждой неделе из weeks."""
    t = Trunk(seed)
    done_s = done_t = 0
    for i, w in enumerate(sorted(weeks)):
        s, tm = dose(w, birth)
        if s > done_s or tm > done_t:
            t.fit(clips, space_epochs=s - done_s, time_epochs=tm - done_t, seed=seed * 100 + i)
            done_s, done_t = s, tm
        yield w, copy.deepcopy(t)


def fingerprint(trunk):
    """Отпечаток всех медленных весов ствола."""
    h = hashlib.sha256()
    for a in (trunk.space.W, trunk.where.W, *trunk.time.p.values(), trunk.r_mean):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def _errors(trunk, clip):
    was, trunk.learning = trunk.learning, False
    try:
        trunk.reset()
        e = np.array([trunk.step(f) for f in clip])
    finally:
        trunk.learning = was
        trunk.reset()
    return e


def scan_sets(seed, n_per_class=60, n_heldout=40, n_voe=30):
    """Все стимулы одного обследования (одни и те же для всех недель)."""
    rng = np.random.default_rng(80_000 + seed)
    held = (womb.womb_env_clips(rng, n_heldout // 2) + stimuli.voe_possible_clips(rng, n_heldout // 2))
    kinds = ("through_wall", "vanish", "teleport")
    voe = [stimuli.voe_pair(kinds[i % 3], rng) for i in range(n_voe)]
    return {"probes": probe_sets(seed, n_per_class), "heldout": held, "voe": voe}


def scan(trunk, sets):
    """Срез одной недели. Ствол не меняется."""
    out = {"probes": {}}
    for name, (clips, y, k, kind) in sets["probes"].items():
        feat = rollout if kind == "rollout" else features
        X = np.array([feat(trunk, c) for c in clips])
        out["probes"][name] = ridge_probe(X, y, k)
    out["pred_err"] = float(np.mean([_errors(trunk, c)[1:].mean() for c in sets["heldout"]]))
    imp, pos = [], []
    for a, b, ev in sets["voe"]:
        pos.append(_errors(trunk, a)[ev:ev + 2].mean())
        imp.append(_errors(trunk, b)[ev:ev + 2].mean())
    out["surprise"] = float(np.mean(imp) / (np.mean(pos) + 1e-12))
    return out


def picture(trunk, sets, n=40):
    """Что показать на картинке: словарь W (8×8 атомов 16×16) и состояния «что» по источникам."""
    clips, y, *_ = sets["probes"]["что"]
    pick = np.concatenate([np.flatnonzero(y == c)[:n] for c in range(4)])
    X = np.array([features(trunk, clips[i])[:64] for i in pick])
    return {"atoms": trunk.space.W.T.reshape(-1, 16, 16).copy(), "states": X, "labels": y[pick]}
