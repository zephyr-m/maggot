"""Пульс живого режима (ZEP-129): удивление, любопытство, скука и фокус — на панели «Жизнь» на ходу."""

import time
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


def _budded():
    """Родительская метакогниция 36 нед и три отпочковавшиеся головы — как в жизни после рождения."""
    from heads.bud import bud  # noqa: PLC0415
    from heads.nest import Nest  # noqa: PLC0415
    from tests.heads.week36 import grown  # noqa: PLC0415

    parent, _, meta, _, _ = grown()
    nest = bud(Nest(parent, meta), parent)
    return parent, {"metacognition": nest.meta, **nest.places}


def test_three_heads_lead_live_tact():
    """Given три головы жизни, When пульс видит кадры (ZEP-141), Then такт идёт через порт голов:
    сознание учит свой быстрый слой и само решает фокус, подсознание слышит, родитель не тронут."""
    parent, heads = _budded()
    before, bud = parent.fingerprint(), heads["consciousness"].bud
    w = [np.copy(a) for a in vars(bud).values() if isinstance(a, np.ndarray)]
    pulse = Pulse(parent, heads=heads)
    rng = np.random.default_rng(0)
    for _ in range(40):
        pulse.see(rng.integers(0, 255, (2, 64, 64, 3), dtype=np.uint8))
    after = [a for a in vars(bud).values() if isinstance(a, np.ndarray)]
    assert any(not np.array_equal(a, b) for a, b in zip(w, after, strict=True))  # сознание училось
    assert heads["subconscious"].heard  # подсказки дня — на ночь
    assert "lead" in pulse.now and parent.fingerprint() == before
    sources = {src for _, slot, _, src in pulse.cycle.journal if slot == "focus" and src}
    assert sources <= {"consciousness"}  # фокус решает только сознание


def test_consciousness_focus_moves_eyes_but_mother_wins():
    """Given сознание взяло кадр в фокус и мяч покатился, When комната показывает кадр, Then глаза
    ловят мяч; When мама показала на кубик, Then фокус — кубик."""
    pos = {"мяч": np.zeros(3), "кубик": np.ones(3)}
    room = SimpleNamespace(where=lambda n: pos[n])
    ep = SimpleNamespace(concepts=["кубик", "мяч"])
    source = live.Room3D(1001, None, pulse=SimpleNamespace(caught=True))
    source._catch(room, ep)  # первый кадр: сравнить не с чем
    assert source.caught is None
    pos["мяч"] = np.array([0.05, 0.0, 0.0])
    source._catch(room, ep)
    assert source.caught == "мяч"
    source.target = "кубик"
    assert (source.target or source.caught) == "кубик"


def test_panel_says_why_consciousness_leads():
    """Given сознание держит фокус по подсказке подсознания, When панель, Then так и написано."""
    text = "\n".join(
        feels({"surprise": 1.0, "curiosity": 0.0, "boredom": 0.5, "lead": "подсказало подсознание"})
    )
    assert "**Ведёт:** сознание — подсказало подсознание" in text


def test_three_heads_fit_the_tact_budget():
    """Given три головы в такте (ZEP-141, риск питча), When пульс видит кадры, Then такт короче 0,1 с."""
    parent, heads = _budded()
    pulse = Pulse(parent, heads=heads)
    eyes = np.random.default_rng(1).integers(0, 255, (20, 2, 64, 64, 3), dtype=np.uint8)
    t0 = time.perf_counter()
    for e in eyes:
        pulse.see(e)
    assert (time.perf_counter() - t0) / len(eyes) < 0.1
