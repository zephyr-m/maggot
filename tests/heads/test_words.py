"""Первые слова (ZEP-78): слово — грань в связке сознания; веха 2.2 = H4."""

import json

import numpy as np
import pytest

from heads.binding import Words
from milestones.stage2 import m2_2_words as m22
from worlds.postnatal.mother import align, record, schedule, transcribe
from worlds.postnatal.mother.words import WORDS


def _toy(shuffle, n=600, seed=0):
    """Сцена понятия — его вектор с шумом; мама называет его в 70 % фраз."""
    rng = np.random.default_rng(seed)
    C = rng.normal(size=(len(WORDS), 24))
    head = Words(24, seed)
    cs = rng.integers(len(WORDS), size=n)
    said = [["смотри", WORDS[c] if rng.random() < 0.7 else "вот"] for c in cs]
    if shuffle:
        said = [said[i] for i in rng.permutation(n)]
    for c, w in zip(cs, said, strict=True):
        head.learn(w, C[c] + 0.5 * rng.normal(size=24))
    pool = {w: C[i] + 0.5 * rng.normal(size=(8, 24)) for i, w in enumerate(WORDS)}
    return head, pool, rng


def test_words_learn_pairs_and_shuffled_is_chance():
    """Голова на настоящих парах выбирает референт, на перемешанных — на уровне случая."""
    head, pool, rng = _toy(False)
    good = m22.trials(head.choose, pool, WORDS, rng, n=30)
    ctrl_head, pool, rng = _toy(True)
    bad = m22.trials(ctrl_head.choose, pool, WORDS, rng, n=30)
    res = m22.check(good, bad)
    assert res.passed and res.metrics["acc_pp"] > 90 and res.metrics["above_chance"] == len(WORDS)
    assert abs(res.metrics["control_pp"] - 25) < 8


def test_expect_ranks_the_named_concept_first():
    """К сцене кота голова ждёт слово «кот»; незнакомое слово ничего не значит."""
    head, pool, _ = _toy(False)
    assert head.expect(pool["кот"][0], WORDS, k=3)[0][0] == "кот"
    assert not head.match("абракадабра", pool["кот"]).any()
    assert head.learn([], pool["кот"][0]).memory == head.memory


def test_check_verdicts():
    """2.2 по пререгу: точность, слова выше шанса, контроль; провал при протекающем контроле."""
    sure = {w: [True] * 40 for w in WORDS}
    chance = {w: [i % 4 == 0 for i in range(40)] for w in WORDS}
    assert m22.check(sure, chance).passed
    assert not m22.check(chance, chance).passed
    assert not m22.check(sure, sure).passed  # контроль выше 30 %: тест протекает
    assert m22.above_chance(chance) == 0


@pytest.mark.slow
def test_words_milestone_on_mother_sessions(tmp_path):
    """Прогон 2.2 на сессиях мамы: пары из grounded.json, эпизоды — в 3D-комнате сессии (ZEP-142),
    зонд на невиданных сценах комнаты."""
    from runs.experiments import words  # noqa: PLC0415

    for k, seed in enumerate((101, 102)):
        d = tmp_path / f"s{k:03d}"
        d.mkdir()
        eps = schedule.make(seed, 10)
        meta = {
            "seed": seed,
            "rate": record.RATE,
            "duration_s": eps[-1].t1,
            "episodes": schedule.to_json(eps),
        }
        (d / "session.json").write_text(json.dumps(meta))
        said = [transcribe.Word(f"смотри {e.concepts[0]}", e.t0 + 1, e.t0 + 2, 0.9) for e in eps]
        align.save(d, align.align(said, eps))
    fast = {"real": False, "body": False, "glade": False}
    res = words.words(1001, words.sessions(tmp_path), words.sight(1001, **fast), **fast)
    assert res.details["n"]["sessions"] == 2 and res.details["n"]["pairs"] > 20
    # 3D-сцены шаров вдали: связка учится, но слабо (31 против 27 % контроля на 134 парах, ZEP-142)
    assert res.metrics["acc_pp"] > res.metrics["control_pp"]
