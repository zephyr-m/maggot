"""Сцены мира 16×16: события, из которых сделаны и утроба, и мир дня, и стимулы вех (ZEP-34).

Здесь только генераторы опыта. Вехи (milestones/), УЗИ (ultrasound/) и родительская метакогниция (parent/)
берут сцены отсюда; сами миры не рисуют.

Все кадры: float32 [T, 16, 16], размыты (гауссовы пятна) и с шумом.
Повтор стимула = тот же клип вместе с шумом.
"""

import numpy as np
import pymunk

from worlds import render16


def _clip_from_tracks(tracks, rng, noise):
    """tracks: список (xs, ys, radius, intensity), xs/ys длины T; NaN = не рисовать."""
    T = len(tracks[0][0])
    out = np.empty((T, render16.SIZE, render16.SIZE), np.float32)
    for t in range(T):
        f = render16.blank()
        for xs, ys, r, inten in tracks:
            if np.isfinite(xs[t]):
                render16.splat(f, xs[t], ys[t], radius=r, intensity=inten)
        out[t] = render16.finish(f, noise, rng)
    return out


# ---------- 1.1 привыкание ----------
def habituation_clip(rng, n_frames=12, noise=0.02):
    """Пятно, плывущее по прямой со случайным началом и скоростью."""
    x0, y0 = rng.uniform(0.2, 0.8, 2)
    ang = rng.uniform(0, 2 * np.pi)
    sp = rng.uniform(0.02, 0.04)
    t = np.arange(n_frames)
    xs = np.clip(x0 + sp * np.cos(ang) * t, 0.05, 0.95)
    ys = np.clip(y0 + sp * np.sin(ang) * t, 0.05, 0.95)
    return _clip_from_tracks([(xs, ys, 0.07, 1.0)], rng, noise)


# ---------- 1.3 нарушение ожидания ----------
VOE_T, VOE_EVENT = 16, 8
WALL_X = 0.5


def voe_pair(kind, rng, noise=0.02):
    """Возвращает (возможный клип, невозможный клип, индекс кадра события).

    Кадры до события одинаковые вплоть до шума.
    through_wall: стена посередине; возможно = отскок, невозможно = проход насквозь.
    vanish: возможно = летит дальше, невозможно = исчез.
    teleport: возможно = летит дальше, невозможно = прыжок в другое место.
    """
    T, ev = VOE_T, VOE_EVENT
    y = rng.uniform(0.25, 0.75)
    t = np.arange(T, dtype=float)
    ys = np.full(T, y)
    if kind == "through_wall":
        v = (WALL_X - 0.06 - 0.1) / (ev - 0.5)  # к кадру ev касается стены
        x_free = 0.1 + v * t
        x_bounce = np.where(t < ev, x_free, 2 * (WALL_X - 0.06) - x_free)
        wall = (np.full(T, WALL_X), np.full(T, 0.5), 0.02, 0.5)
        wall2 = (np.full(T, WALL_X), np.full(T, 0.2), 0.02, 0.5)
        wall3 = (np.full(T, WALL_X), np.full(T, 0.8), 0.02, 0.5)
        poss = [(x_bounce, ys, 0.06, 1.0), wall, wall2, wall3]
        imp = [(x_free, ys, 0.06, 1.0), wall, wall2, wall3]
    else:
        v = rng.uniform(0.03, 0.045)
        x0 = rng.uniform(0.05, 0.15)
        xs = x0 + v * t
        poss = [(xs, ys, 0.06, 1.0)]
        if kind == "vanish":
            xi = np.where(t < ev, xs, np.nan)
            imp = [(xi, ys, 0.06, 1.0)]
        elif kind == "teleport":
            yj = np.where(t < ev, ys, 1.0 - ys + np.sign(0.5 - y) * 0.1)
            imp = [(xs, yj, 0.06, 1.0)]
        else:
            raise ValueError(kind)
    seed = int(rng.integers(2**31))
    a = _clip_from_tracks(poss, np.random.default_rng(seed), noise)
    b = _clip_from_tracks(imp, np.random.default_rng(seed), noise)
    return a, b, ev


def voe_possible_clips(rng, n, noise=0.02):
    """Обучающий набор: только возможные события (невозможного в утробе нет)."""
    kinds = ("through_wall", "vanish", "teleport")
    return [voe_pair(kinds[i % 3], rng, noise)[0] for i in range(n)]


# ---------- 1.2 тест Бейтсона (Pymunk) ----------
BATESON_RULES = [(e, m) for e in (0.1, 0.95) for m in (0.3, 8.0)]  # (упругость, масса)


def bateson_clip(elasticity, mass, look_intensity, look_radius, rng, n_frames=50, noise=0.02):
    """Шар падает на пол и катится в лёгкий шар-зонд.

    Правило (физика): упругость видна по отскоку, масса — по толчку зонда.
    Внешность (яркость, размер пятна) на физику не влияет: физический радиус один.
    """
    Wd, Hd, r = 600.0, 400.0, 14.0
    sp = pymunk.Space()
    sp.gravity = (0, -900)
    for a, b in [((0, 0), (Wd, 0)), ((0, 0), (0, Hd)), ((Wd, 0), (Wd, Hd))]:
        s = pymunk.Segment(sp.static_body, a, b, 2)
        s.friction, s.elasticity = 0.6, 1.0
        sp.add(s)

    def ball(x, y, m, e):
        body = pymunk.Body(m, pymunk.moment_for_circle(m, 0, r))
        body.position = (x, y)
        sh = pymunk.Circle(body, r)
        sh.friction, sh.elasticity = 0.6, e
        sp.add(body, sh)
        return body

    x0 = 120 + rng.uniform(-20, 20)
    h0 = 220 + rng.uniform(-20, 20)
    test = ball(x0, h0, mass, elasticity)
    test.velocity = (230 + rng.uniform(-15, 15), 0)
    probe = ball(430 + rng.uniform(-10, 10), r, 1.0, 0.5)
    xs, ys, px, py = [], [], [], []
    for _ in range(n_frames):
        for _ in range(6):
            sp.step(1 / 100)
        xs.append(test.position.x / Wd)
        ys.append(test.position.y / Hd)
        px.append(probe.position.x / Wd)
        py.append(probe.position.y / Hd)
    tracks = [
        (np.array(xs), np.array(ys), look_radius, look_intensity),
        (np.array(px), np.array(py), 0.05, 0.5),
    ]
    return _clip_from_tracks(tracks, rng, noise)


def bateson_pairs(rng, n_pairs=200, noise=0.02):
    """Половина пар: одно правило, разная внешность (метка 1).
    Половина: разные правила, похожая внешность (метка 0)."""
    looks = [(0.45, 0.03), (1.0, 0.09)]  # (яркость, радиус пятна)
    pairs = []
    for i in range(n_pairs):
        same = i % 2 == 0
        ra = BATESON_RULES[rng.integers(4)]
        if same:
            rb = ra
            la, lb = looks[0], looks[1]
            if rng.random() < 0.5:
                la, lb = lb, la
        else:
            rb = BATESON_RULES[(BATESON_RULES.index(ra) + rng.integers(1, 4)) % 4]
            la = lb = looks[rng.integers(2)]
        a = bateson_clip(*ra, *la, rng, noise=noise)
        b = bateson_clip(*rb, *lb, rng, noise=noise)
        pairs.append((a, b, int(same), ra, rb))
    return pairs


def day_clips(seed, n, length=16, g=0.004, elasticity=0.8):
    """Новый для родительской метакогниции мир: брошенный мяч падает по параболе и отскакивает от пола.

    В утробе предметы плыли по прямой или стояли; ускорения родительская метакогниция ещё не видела.
    """
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        x, y = rng.uniform(0.1, 0.9), rng.uniform(0.5, 0.9)
        vx, vy = rng.uniform(-0.04, 0.04), rng.uniform(-0.01, 0.03)
        xs, ys = [], []
        for _ in range(length):
            xs.append(x)
            ys.append(y)
            vy -= g
            x += vx
            y += vy
            if y < 0.08:
                y, vy = 0.16 - y, -vy * elasticity
            if not 0.05 <= x <= 0.95:
                vx, x = -vx, float(np.clip(x, 0.05, 0.95))
        out.append(_clip_from_tracks([(np.array(xs), np.array(ys), 0.06, 1.0)], rng, 0.02))
    return out


def future_clip(rng, n_frames=8, noise=0.02):
    """Пятно плывёт влево или вправо с разной скоростью; возвращает (клип, x в последнем кадре)."""
    d = rng.choice([-1, 1])
    sp = rng.uniform(0.02, 0.06)
    x0, y = rng.uniform(0.25, 0.75), rng.uniform(0.2, 0.8)
    xs = x0 + d * sp * np.arange(n_frames)
    return _clip_from_tracks([(xs, np.full(n_frames, y), 0.07, 1.0)], rng, noise), xs[-1]
