"""2.5 на руках (ZEP-105): спаренная игрушка идёт путём привязанной, рывки — по своему сиду."""

from pathlib import Path

import pytest

from runs.experiments import hands
from worlds.room3d import body


def test_yoked_toy_follows_tied_path(monkeypatch):
    body.fetch()
    monkeypatch.setattr(hands, "_phases", lambda: [20, 40, 20])  # короткий опыт
    rate, path = hands.session(7)
    assert len(rate) == 3 and len(path) == 80
    again, _ = hands.session(7)
    assert again == rate  # детерминизм по сиду
    _, yoked = hands.session(8, yoked=path)
    for (q, _), (q2, _) in zip(path, yoked, strict=True):
        assert q2 == pytest.approx(q)


def test_no_reward_in_hands_experiment():
    """Награды нет: мир только отвечает на взмах."""
    text = Path(hands.__file__).read_text(encoding="utf-8").lower()
    assert "reward" not in text
    assert "награда" not in text
