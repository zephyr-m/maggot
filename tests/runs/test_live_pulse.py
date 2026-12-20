"""Пульс живого режима (ZEP-129): удивление, любопытство, скука и фокус — на панели «Жизнь» на ходу."""

from types import SimpleNamespace

import numpy as np

from runs import live
from runs.live.pulse import Pulse
from runs.live.report import feels
from tests.parent.newborn import newborn
from tests.runs.test_live import _View


def test_pulse_feels_without_touching_the_brain():
    """Given мозг при рождении, When пульс видит кадры глаз, Then есть три числа, а мозг тот же."""
    parent = newborn(1001)
    before = parent.fingerprint()
    pulse = Pulse(parent)
    rng = np.random.default_rng(0)
    for _ in range(8):
        pulse.see(rng.integers(0, 255, (2, 64, 64, 3), dtype=np.uint8))
    now = pulse.now
    assert set(now) == {"surprise", "curiosity", "boredom"}
    assert now["surprise"] > 0 and now["curiosity"] >= 0 and 0 < now["boredom"] <= 1
    assert parent.fingerprint() == before and not parent.values  # жизнь не тронута


def test_panel_says_who_leads_focus_and_feelings():
    """Given пульс и фокус, When панель, Then ведёт сознание, фокус с маминым взглядом и три чувства."""
    text = "\n".join(
        feels({"surprise": 1.2, "curiosity": 0.1, "boredom": 0.5, "focus": "мяч", "pointed": True})
    )
    assert "**Ведёт:** сознание" in text and "**Фокус:** мяч — мама показала 👉" in text
    assert "**Удивление:** 1.20" in text and "**Любопытство:** 0.10" in text and "**Скука:** 0.50" in text
    assert feels(None) == []  # 2D-мир: пульса нет


def test_panel_updates_while_talking(tmp_path, monkeypatch):
    """Given разговор без слов, When идут такты микрофона, Then панель обновляется раз в VITALS_EVERY с."""
    life = live.Life.open(tmp_path, 1001)
    shown = []
    view = _View()
    view.vitals = shown.append
    ep = SimpleNamespace(i=0, caption=lambda: "мяч")
    source = SimpleNamespace(show=lambda *a: None, now=lambda: {"focus": "мяч"}, vec=lambda e: np.zeros(3))
    mind = live.Mind(source, [ep], None, view, life=life)
    monkeypatch.setattr(live.schedule, "at", lambda eps, t: ep)  # один длинный эпизод
    monkeypatch.setattr(live, "probs", lambda head, x: np.full(22, 1 / 22))
    for k in range(1, 11):
        mind.tick(k * 0.5)
    assert len(shown) == 2 and all("**Фокус:** мяч" in t for t in shown)
