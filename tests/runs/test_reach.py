"""2.7 тянуться и брать (ZEP-101): спаренный учится по чужим ощущениям руки, награды нет."""

from pathlib import Path

import numpy as np

from milestones import thresholds as T
from milestones.stage2 import m2_7_reach as m27
from runs.experiments import reach
from worlds.room3d import body


def test_session_days_and_yoked_learns_from_tied(monkeypatch):
    body.fetch()
    monkeypatch.setattr(T, "REACH_DAYS", 2)
    monkeypatch.setattr(T, "REACH_BURSTS", 4)
    share, felt = reach.session(7)
    assert len(share) == 2 and len(felt) == 8 and all(0 <= s <= 1 for s in share)
    again, felt2 = reach.session(7)
    assert again == share and np.allclose(felt, felt2)  # детерминизм по сиду
    yoked, mine = reach.session(8, yoked=felt)
    assert len(yoked) == 2 and not np.allclose(mine, felt)  # своя рука своя, учится по чужой


def test_check_gain_and_margin():
    res = m27.check([0.1, 0.1, 0.2, 0.5, 0.5], [0.1, 0.1, 0.1, 0.1, 0.1])
    assert res.metrics["grasp_gain"] == 0.4 and res.metrics["yoked_margin"] == 0.4


def test_no_reward_in_reach_experiment():
    """Награды нет: тянуться учит своя рука, хват — рефлекс."""
    text = Path(reach.__file__).read_text(encoding="utf-8").lower()
    assert "reward" not in text
    assert "награда" not in text.replace("награды нет", "")


def test_prime_variant_named_and_registered():
    from runs.config import EXPERIMENTS  # noqa: PLC0415

    assert "reach_prime" in EXPERIMENTS and m27.NAME_PRIME != m27.NAME
    res = m27.check([0.0, 0.0, 0.3, 0.3], [0.0] * 4, m27.NAME_PRIME)
    assert res.name == m27.NAME_PRIME
