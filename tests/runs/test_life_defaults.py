"""Файл жизни хранит словари по умолчанию (ZEP-145): SEEKING родителя после чтения работает."""

from collections import defaultdict, deque
from functools import partial

import numpy as np
import pytest

from runs.live import life as L
from runs.live import migrations
from tests.parent.newborn import newborn


def test_parent_steps_after_life_round_trip(tmp_path):
    """Given родитель при рождении, When пишу и читаю файл жизни, Then step() идёт (не KeyError),
    а счётчики SEEKING — снова словари по умолчанию."""
    L.write(tmp_path / "x.npz", {"parent": newborn(1001)})
    parent = L.read(tmp_path / "x.npz")["parent"]
    s = parent.seeking
    assert isinstance(s.visits, defaultdict) and s.visits.default_factory is int
    assert isinstance(s.lp, defaultdict) and s.errs.default_factory().maxlen == s.window
    parent.learning = False
    parent.reset()
    for f in np.random.default_rng(0).random((12, 16, 16)):
        parent.step(f)
    assert parent.values  # SEEKING посчитал кадр


def test_deque_and_defaultdict_round_trip(tmp_path):
    """Given окна deque и словари с фабриками, When пишу и читаю, Then типы, фабрики и длины окон те же."""
    x = {"d": defaultdict(partial(deque, maxlen=3)), "n": defaultdict(list)}
    x["d"][0].extend([1.0, 2.0, 3.0, 4.0])
    L.write(tmp_path / "x.npz", {"x": x})
    y = L.read(tmp_path / "x.npz")["x"]
    assert list(y["d"][0]) == [2.0, 3.0, 4.0] and y["d"][0].maxlen == 3 and y["n"]["new"] == []


def test_old_life_gets_seeking_defaults_back():
    """Given дерево старой жизни, где SEEKING записан обычными словарями, When шаг переноса 3,
    Then у счётчиков и окон снова фабрики, и родитель читается со словарями по умолчанию."""
    seeking = {
        "$o": migrations.SEEKING,
        "d": {"window": 4, "visits": {"$d": [[0, 2]]}, "lp": {"$d": []}, "errs": {"$d": []}},
    }
    tree, _ = migrations.seeking_defaults(
        {"$d": [["parts", {"$d": [["parent", {"d": {"seeking": seeking}}]]}]]}, []
    )
    got = L.decode(seeking, [])
    assert got.visits[0] == 2 and got.visits[7] == 0 and got.lp[1] == 0.0 and got.errs[5].maxlen == 4
    assert tree["$d"][0][1]["$d"][0][1]["d"]["seeking"] is seeking


def test_unknown_factory_is_loud(tmp_path):
    """Given словарь по умолчанию с фабрикой-лямбдой, When пишу жизнь, Then LifeError, а не тихий обычный словарь."""
    with pytest.raises(L.LifeError, match="фабрику"):
        L.write(tmp_path / "x.npz", {"x": defaultdict(lambda: [0.0, 0.0])})
