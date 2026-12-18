"""Правила с автором (ZEP-24): запись, доверие автор → игра → правило, два темпа, мост ствол → запись."""

import copy

import numpy as np

from milestones.thresholds import HELDOUT_SEEDS
from trunk.gestation import born
from trunk.mind import rules
from trunk.mind.rules import PHYSICS, SELF, RuleBook, Trust
from worlds import scenes
from worlds.prenatal import womb

SEED = HELDOUT_SEEDS[0]
TEACHER = "учитель"
S = np.array([1.0, 0.0])  # ситуация
_CACHE = {}


def test_physics_is_hard_to_overturn_people_are_not():
    """§4: физике верят почти безусловно, вес человека плавает."""
    tr = Trust()
    for key in ((PHYSICS,), (PHYSICS, "g"), (TEACHER,), (TEACHER, "g")):
        tr.add(key, 0, 10)
    assert tr.value(PHYSICS, "g") > 0.95
    assert tr.value(TEACHER, "g") < 0.2


def test_rule_level_catches_stale_authority():
    """v4: устаревший учитель ловится доверием по правилу, а не по игре."""
    tr = Trust()
    tr.add((TEACHER,), 90, 100)
    tr.add((TEACHER, "g"), 45, 50)
    tr.add((TEACHER, "g", 7), 0, 5)  # одно правило в игре устарело
    assert tr.value(TEACHER, "g") > 0.8
    assert tr.value(TEACHER, "g", 7) < 0.5


def test_conflict_is_resolved_by_author_weight():
    book = RuleBook(tau=0.01, radius=0.1)
    book.write(S, 0, [1.0], TEACHER, "g", t=0)
    i = book.write(S, 0, [0.0], PHYSICS, "g", t=1)
    out, w, j = book.predict(S, 0, "g")
    assert j == i and out[0] == 0.0 and w > 0.9
    assert book.predict(S, 1, "g") is None  # другое действие — другое правило


def test_rule_carries_author_and_birth():
    book = RuleBook(tau=0.01, radius=0.1)
    i = book.write(2 * S, None, [0.5], TEACHER, "утроба", t=42, where="речь")
    r = book.rules[i]
    assert r.author == TEACHER and r.birth == rules.Birth(42, "утроба", TEACHER, "речь")
    assert np.isclose(np.linalg.norm(r.situation), 1.0)


def test_cap_stops_new_rules():
    book = RuleBook(tau=0.01, radius=0.1, cap=1)
    assert book.write(S, 0, [0.0], SELF, "g", t=0) == 0
    assert book.write(S, 1, [0.0], SELF, "g", t=1) is None


def test_fast_flag_then_sleep_sends_stale_rule_to_review():
    """§6, §9.1: днём — флаги, во сне — пересмотр устаревшего правила с отметкой, где и когда."""
    book = RuleBook(tau=0.01, radius=0.1)
    i = book.write(S, 0, [1.0], TEACHER, "g", t=0)
    for _ in range(10):
        book.check(S, 0, [1.0], "g")
    book.sleep(t=10, game="g")
    before = book.weight(i, "g")
    for _ in range(5):  # правила игры поменялись
        assert book.check(S, 0, [0.0], "g") == 0
    assert book.rules[i].flags == 5
    report = book.sleep(t=20, game="g")
    assert report["stale"] == [i]
    assert book.rules[i].reviews == [(20, "g")]
    assert book.rules[i].flags == 0
    assert book.weight(i, "g") < before / 2


def test_sleep_notices_changed_author():
    book = RuleBook(tau=0.01, radius=0.1)
    for _ in range(30):
        book.claim(TEACHER, [1.0], [1.0], "g")
    assert book.sleep(0, "g")["changed"] == []
    for _ in range(10):
        book.claim(TEACHER, [1.0], [0.0], "g")
    changed = book.sleep(1, "g")["changed"]
    assert (TEACHER,) in changed and (TEACHER, "g") in changed
    assert book.trust.value(TEACHER, "g") < 0.5  # старый авторитет не держит вес


def test_action_of_reads_efference_copy():
    cmd = np.zeros(womb.N_CMD)
    assert rules.action_of(cmd) is None
    cmd[2] = 1
    assert rules.action_of(cmd) == 2


def trained(seed):
    if seed not in _CACHE:
        _CACHE[seed] = born(seed)
    return copy.deepcopy(_CACHE[seed])


def test_bridge_trunk_to_rules():
    """Мост: ствол при рождении смотрит утробу и мир дня, правила пишутся с автором и
    условиями рождения. Ситуации мира дня ствол видит иначе, чем утробу, поэтому правила
    утробы мир дня не трогает (не забываются), а неверные правила дня во сне уходят на
    пересмотр с отметкой. Ствол при этом не меняется (опыт только через Trunk.frozen)."""
    t = trained(SEED)
    clips = womb.womb_clips(SEED + 100)
    probe = clips[0]
    before = t.errors(probe)
    book = rules.calibrate(t, clips[:20])
    assert book.tau > 0 and 0 < book.radius < 2
    k = 0
    for c in clips[20:60]:
        k = rules.experience(book, t, c, "утроба", k)
    assert book.rules and all(r.author == PHYSICS and r.birth.game == "утроба" for r in book.rules)
    assert [r.birth.t for r in book.rules] == sorted(r.birth.t for r in book.rules)
    book.sleep(k, "утроба")
    n_womb = len(book.rules)
    for c in scenes.day_clips(20_000 + SEED, 40):
        k = rules.experience(book, t, c, "день", k)
    report = book.sleep(k, "день")
    assert report["stale"]
    assert all(
        book.rules[i].birth.game == "день" and book.rules[i].reviews == [(k, "день")] for i in report["stale"]
    )
    assert not any(r.reviews for r in book.rules[:n_womb])
    assert len(book.rules) > n_womb
    for game in ("утроба", "день"):  # модель знает свой вес по каждой игре
        assert sum(book.trust.counts[(SELF, game)]) > 0
    np.testing.assert_allclose(t.errors(probe), before)
