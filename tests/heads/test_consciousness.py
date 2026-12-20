"""Сознание (ZEP-65): ведёт фокус поверх внимания, пометка «больно» на t0+2, быстрый слой, журнал слотов."""

import numpy as np
from week36 import SEED, grown

from heads.bud import bud
from heads.consciousness import PAIN, Agency
from heads.nest import Nest
from parent.mind import Cycle
from spine.reflex import fetal_arc
from worlds.prenatal import womb


def _led():
    parent, _, meta, _, test = grown()
    return parent, bud(Nest(parent, meta), parent), test


def test_pain_mark_after_reflex_only_on_push():
    """Толчок: t0 — рефлекс, t0+1 — «больно», t0+2 — пометка сознания в фокусе; раньше её нет.
    Без толчка пометки нет. Рефлекс сознание не запускает: дуга уже прожита в теле."""
    parent, nest, _ = _led()
    pushed = womb.womb_env_clips(np.random.default_rng(7), 6, loop=fetal_arc(SEED), push_rate=1.0)
    pushed = [c for c in pushed if c.felt[:, 0].any()]
    calm = womb.womb_env_clips(np.random.default_rng(8), 4, loop=fetal_arc(SEED), push_rate=0.0)
    assert len(pushed) >= 3
    for c in pushed:
        t0 = int(np.flatnonzero(c.felt[:, 0])[0])
        with parent.frozen():
            out = Cycle(parent, nest).live(c)
            assert np.array_equal(parent.felts, c.felt)  # тело то же: рефлекс не от сознания
        marks = [k for k, (seen, _) in enumerate(out) if seen["focus"] and seen["focus"].content == PAIN]
        assert marks and marks[0] == t0 + 2
    for c in calm:
        with parent.frozen():
            out = Cycle(parent, nest).live(c)
        assert all(not (seen["focus"] and seen["focus"].content == PAIN) for seen, _ in out)


def test_consciousness_leads_focus_like_attention():
    """Г4: где внимание пускает кадр в фокус, сознание ставит тот же регион; пишет фокус оно."""
    parent, nest, test = _led()
    with parent.frozen():
        led = Cycle(parent, nest).live(test[0])
    with parent.frozen():
        alone = Cycle(parent).live(test[0])
    focus = [(s["focus"].content, s["focus"].source) if s["focus"] else None for s, _ in led]
    ref = [s["focus"].content if s["focus"] else None for s, _ in alone]
    assert [f and f[0] for f in focus] == ref
    assert {f[1] for f in focus if f} <= {"consciousness"} and any(focus)


def test_fast_layer_learns_by_day():
    """Сознание — быстрый темп: его веса меняются днём (подсознание днём не учится)."""
    parent, nest, test = _led()
    w = nest.places["consciousness"].bud.w.copy()
    sub = nest.places["subconscious"].bud.w.copy()
    with parent.frozen():
        Cycle(parent, nest).live(test[0])
    assert not np.array_equal(nest.places["consciousness"].bud.w, w)
    assert np.array_equal(nest.places["subconscious"].bud.w, sub)


def test_slot_journal_records_changes():
    parent, nest, test = _led()
    with parent.frozen():
        cyc = Cycle(parent, nest)
        cyc.live(test[0])
    assert cyc.journal and all(slot in ("focus", "goal") for _, slot, *_ in cyc.journal)
    ticks = [n for n, *_ in cyc.journal]
    assert ticks == sorted(ticks)
    assert any(src == "consciousness" for *_, src in cyc.journal)


def test_agency_feels_own_kicks_not_yoked():
    """«Это сделал я» (ZEP-86): движение от своей ножки — контингентность высокая, от чужой — ≈ 0."""
    rng = np.random.default_rng(0)
    own, other = Agency(), Agency()
    for _ in range(3000):
        mine, theirs = rng.random() < 0.1, rng.random() < 0.1
        own.see(mine, float(mine) + rng.normal(0, 0.1))
        other.see(mine, float(theirs) + rng.normal(0, 0.1))
    assert own.contingency > 0.5
    assert other.contingency < 0.15  # шум 12 весов NLMS, не связь
    starts = [np.mean([a.start(rng) for _ in range(5000)]) for a in (other, own)]
    assert starts[1] > 2 * starts[0]  # своя ножка объясняет мир — толчков чаще


def test_reach_learns_where_its_hand_goes():
    """Тянуться (ZEP-101): обратная модель по своим взмахам находит команду к цели."""
    from heads.consciousness import Reach  # noqa: PLC0415

    rng = np.random.default_rng(0)
    A = rng.normal(size=(3, 4)) * 0.1  # «рука»: где кисть от команды, м
    hand = lambda q: A @ q + np.array([0.1, 0.1, 0.2])  # noqa: E731
    goal = hand(np.array([0.5, -0.3, 0.2, 0.4]))
    reach = Reach(4)
    miss = []
    for day in range(8):
        for _ in range(30):
            q = reach.aim(goal, rng, day)
            reach.learn(hand(q), q)
        miss.append(np.linalg.norm(hand(reach.aim(goal, np.random.default_rng(1), 20)) - goal))
    assert miss[-1] < 0.25 * miss[0]


def test_reach_without_forgetting_does_not_wind_up():
    """2.7′ (ZEP-111): без забывания ковариация RLS не растёт даже при тихом лепете (нет windup)."""
    from heads.consciousness import REACH_FORGET_PRIME, Reach  # noqa: PLC0415

    rng = np.random.default_rng(0)
    goal = np.array([0.15, 0.2, 0.17])
    wound, calm = Reach(4), Reach(4, forget=REACH_FORGET_PRIME)
    for _ in range(240):  # 8 дней по 30 взмахов, рука почти на месте
        hand = goal + rng.normal(0, 1e-3, 3)
        q = rng.normal(0, 1e-3, 4)
        wound.learn(hand, q)
        calm.learn(hand, q)
    assert np.trace(calm.P) <= 40.0 < np.trace(wound.P)


def test_voice_recalls_parts_and_keeps_closer_tries():
    """Повтор (ZEP-102): по каждой части — поза из лепета, где она звучала ближе; подстройка не хуже."""
    from heads.consciousness import Voice, distance  # noqa: PLC0415

    rng = np.random.default_rng(0)
    hear = np.tanh  # «ухо»: части × полосы из поз
    nudge = lambda p, r, s: p + r.normal(0, s, p.shape)  # noqa: E731
    skill = Voice()
    for _ in range(50):
        p = rng.normal(size=(3, 4))
        skill.babbled(p, hear(p))
    target = hear(np.stack([skill.poses[7][0], skill.poses[3][1], skill.poses[9][2]]))
    assert np.allclose(
        skill.recall(target), np.stack([skill.poses[7][0], skill.poses[3][1], skill.poses[9][2]])
    )
    far = hear(rng.normal(size=(3, 4)) * 3)
    _, heard, first = skill.repeat(far, hear, nudge, rng, 20)
    assert distance(heard, far) <= first
