"""Рабочая память и такт первой головы (ZEP-27): слоты ситуации, фокуса и цели."""

import copy

import numpy as np
import pytest
from newborn import newborn

from milestones.thresholds import HELDOUT_SEEDS
from parent.gestation import heldout_womb
from parent.head import JOURNAL, ConfidenceHead, features, rollout
from parent.mind import SLOTS, Cycle, Workspace, rules
from parent.mind.salience import GameChoice
from parent.parent import CONTEXT, Parent
from parent.seeking import SIGNALS, Seeking
from spine.reflex import FELT, fetal_arc
from worlds import scenes
from worlds.prenatal import womb

SEED = HELDOUT_SEEDS[0]


def trained():
    return newborn(SEED)


def test_slot_holds_until_stronger_or_faded():
    """Слабый кусок не вытесняет свежий; угасший — вытесняет; забытый слот пустеет."""
    ws = Workspace(decay=0.5, floor=0.1)
    assert ws.offer("focus", "b", 1.0, "x")
    ws.tick()
    assert not ws.offer("focus", "c", 0.4, "x")  # держится 1.0·0.5 = 0.5
    assert ws.broadcast()["focus"].content == "b"
    ws.tick()
    assert ws.offer("focus", "c", 0.4, "x")  # угасло до 0.25
    seen = ws.broadcast()
    assert set(seen) == set(SLOTS)
    assert seen["focus"].content == "c" and seen["focus"].age == 0 and seen["goal"] is None
    ws.tick()
    ws.tick()  # 0.4·0.25 = 0.1 — ещё держится, дальше забывается
    assert ws.broadcast()["focus"] is not None
    ws.tick()
    assert ws.broadcast()["focus"] is None


def test_cycle_needs_born_parent():
    """Такт идёт только у рождённой родительской метакогниции: без влечения SEEKING оценивать нечем."""
    with pytest.raises(ValueError):
        Cycle(Parent(0))


def test_tick_is_head_and_parent_in_one_pass():
    """Такт на отложенной утробе: p головы до кадра — то же, что в её обучении (rollout),
    ситуация = r_t родительской метакогниции, сигналы SEEKING — из самой родительской метакогниции, без контекста оценки нет.
    Действия в такте нет. Под frozen() родительская метакогниция и её влечение после жизни те же."""
    t = trained()
    head = ConfidenceHead().fit(t, heldout_womb(SEED)[0][:40])
    clip = heldout_womb(SEED)[1][0]
    X, E, _ = rollout(t, clip)
    visits = dict(t.seeking.visits)
    with t.frozen():
        cyc = Cycle(t, head)
        out = cyc.live(clip)
        r_last = t.rs[-1].copy()
    assert len(out) == len(clip)
    assert all(s is None for _, s in out[:CONTEXT])
    sig = [s for _, s in out[CONTEXT:]]
    assert np.allclose([s["confidence"] for s in sig], head.prob(X))
    assert np.allclose([s["surprise"] for s in sig], E / t.seeking.tau)
    seen, last = out[-1]
    assert set(seen) == set(SLOTS)
    assert np.allclose(seen["situation"].content["r"], r_last)
    assert seen["situation"].content["confidence"] == last["confidence"]
    assert seen["situation"].content["region"] == clip.source
    assert not hasattr(cyc, "act")  # выбор действия только после рождения (§5)
    assert dict(t.seeking.visits) == visits and len(t.fast.K) == 0


def test_focus_jumps_to_impossible_event():
    """Привычная сцена перестаёт проходить в фокус; невозможное исчезновение проходит."""
    t = trained()
    rng = np.random.default_rng(5)
    cyc = Cycle(t)
    clip = scenes.habituation_clip(rng, n_frames=16)
    for _ in range(6):
        out = cyc.live(clip, region="same")  # быстрая память гасит повтор
    assert not any(s["admit"] for _, s in out[CONTEXT:])
    _possible, impossible, ev = scenes.voe_pair("vanish", rng)
    t.learning = False
    out = cyc.live(impossible, region="vanish")
    assert any(seen["focus"] is not None and seen["focus"].content == "vanish" for seen, _ in out[ev:])


def test_region_is_game_choice():
    """Регион такта называет выбор игры по ситуации клипа: тот же клип — та же игра."""
    t = trained()
    clips = heldout_womb(SEED)[1][:3]
    cyc = Cycle(t, games=GameChoice())
    games = [cyc.region_of(c) for c in [*clips, clips[0]]]
    assert games[-1] == games[0]
    cyc.live(clips[1])
    assert t.region == games[1]


def test_rules_in_tick_are_the_same_experience():
    """Правила в такте — тот же опыт, что rules.experience: те же правила с автором «физика»,
    то же доверие; до кадра такт называет правило и вес его автора."""
    t = trained()
    clips = heldout_womb(SEED)[0]
    book = rules.calibrate(t, clips[:10])
    twin = copy.deepcopy(book)
    for c in clips[10:20]:
        rules.experience(book, t, c, "утроба")
    cyc = Cycle(t, book=twin)
    with t.frozen():
        out = [x for c in clips[10:20] for x in cyc.live(c, region="утроба")]
    assert len(twin.rules) == len(book.rules) > 0
    for a, b in zip(twin.rules, book.rules, strict=True):
        assert a.author == b.author == rules.PHYSICS and a.action == b.action
        np.testing.assert_allclose(a.situation, b.situation)
        np.testing.assert_allclose(a.outcome, b.outcome)
    assert twin.log == book.log
    named = [seen["situation"].content["rule"] for seen, s in out if s is not None]
    assert any(r is not None and 0 < r["weight"] <= 1 for r in named)
    assert all(s["rule_hits"] >= 0 for _, s in out if s is not None)


class ScriptParent:
    """Родительская метакогниция-сценарий: «кадр» — готовая ошибка ожидания. Проверяет проводку такта."""

    def __init__(self):
        self.seeking, self.region = Seeking(tau=1.0), 0
        self.reset()

    def reset(self):
        self.rs, self.values, self.felts = [], [], []

    def step(self, frame, body=None, felt=None):
        if len(self.rs) >= CONTEXT:
            self.values.append(self.seeking.observe(float(frame), self.region))
        self.rs.append(np.zeros(1))
        self.felts.append(np.zeros(len(FELT)) if felt is None else felt)
        return float(frame)


def test_goal_is_learning_not_noise_and_fades():
    """Цель — регион, где ошибка падает, а не шумный телевизор. Пока регион не выучен,
    цель держится; когда в нём учить нечего, цель угасает и слот пустеет."""
    rng = np.random.default_rng(0)
    cyc = Cycle(ScriptParent())
    for k in range(4):
        cyc.live(3.0 * np.exp(-(np.arange(16) + 16 * k) / 40), region="learn")
        cyc.live(3.0 + 0.3 * rng.normal(size=16), region="tv")
        goal = cyc.workspace.broadcast()["goal"]
        assert goal is not None and goal.content == "learn" and goal.source == "seeking"
    for _ in range(4):
        out = cyc.live(np.full(16, 0.01), region="learn")  # выучено: прогресса больше нет
    assert cyc.parent.seeking.lp["learn"] == 0
    assert out[-1][0]["goal"] is None


def test_reflex_pain_consciousness_in_tick_on_born_parent():
    """Спинной мозг в такте (ZEP-44) на родительской метакогниции из вынашивания: толчок извне в теле с дугой
    этого же плода → такт t0 видит рефлекс, t0+1 — «больно» и валентность < 0 в ценности
    родительской метакогниции, t0+2 — событие гнезда сознания. Метакогниция видит журнал прошлого кадра и после
    рефлекса менее уверена. Запустить рефлекс такт не может: дуга уже прожита в теле."""
    t = trained()
    head = ConfidenceHead().fit(t, heldout_womb(SEED)[0][:60])
    clips = womb.womb_env_clips(np.random.default_rng(7), 6, loop=fetal_arc(SEED), push_rate=1.0)
    clips = [c for c in clips if c.felt[:, 0].any()]
    after, usual = [], []
    for c in clips:
        t0 = int(np.flatnonzero(c.felt[:, 0])[0])
        with t.frozen():
            cyc = Cycle(t, head)
            out = cyc.live(c)
            felt = [seen["situation"].content["felt"] for seen, _ in out]
            assert np.array_equal(t.felts, c.felt)
        with t.frozen():  # что голова видит перед кадром t0+1: журнал кадра t0
            for x in zip(c[: t0 + 1], c.body, c.felt, strict=False):
                t.step(*x)
            journal = features(t, c.body[t0 + 1, : womb.N_CMD], [1.0, 1.0])[-len(SIGNALS) - len(JOURNAL) :]
        assert [f["reflex"] for f in felt].index(1.0) == t0
        assert [f["hurt"] for f in felt].index(1.0) == t0 + 1
        assert [f["consciousness"] for f in felt].index(1.0) == t0 + 2
        assert out[t0 + 1][1]["valence"] < 0 == out[t0 - 1][1]["valence"]
        assert journal[: len(JOURNAL)].tolist() == [1.0, 0.0]  # рефлекс был, «больно» ещё нет
        after.append(out[t0 + 1][1]["confidence"])
        usual.append(np.median([s["confidence"] for _, s in out[CONTEXT:]]))
    assert len(clips) >= 4
    assert np.mean(after) < np.mean(usual)
