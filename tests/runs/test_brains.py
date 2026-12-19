"""Мозг сида растёт один раз на код, сиды идут параллельно (ZEP-80)."""

import importlib

from runs import brains


def _square(seed):
    return seed * seed


def test_brain_grows_once_per_code(tmp_path, monkeypatch):
    monkeypatch.setenv("MAGGOT_BRAINS", str(tmp_path))
    b = importlib.reload(brains)
    calls = []
    monkeypatch.setattr(b, "born", lambda seed, clips: calls.append(seed) or seed)
    monkeypatch.setattr(b, "womb_of", lambda seed, **kw: None)
    assert b.brain(7) == 7 and b.brain(7) == 7 and calls == [7]  # второй раз — из кэша
    monkeypatch.setattr(b, "code_version", lambda: "другой код")
    b.brain(7)
    assert calls == [7, 7]  # код поменялся — растёт заново
    importlib.reload(brains)


def test_code_version_stable_and_per_seed_keeps_order():
    assert brains.code_version() == brains.code_version()
    assert brains.per_seed(_square, [3, 1, 2]) == [9, 1, 4]
