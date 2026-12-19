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


def _count(seed):
    with (brains.CACHE / "calls.txt").open("a") as f:  # след каждого настоящего вызова
        f.write(f"{seed}\n")
    return seed + 1


def test_per_seed_result_cached_per_code(tmp_path, monkeypatch):
    """Итог вехи сида считается один раз на код (ZEP-107); другой код — заново."""
    monkeypatch.setenv("MAGGOT_BRAINS", str(tmp_path))
    b = importlib.reload(brains)
    assert b.per_seed(_count, [5], code=("runs",)) == [6]
    assert b.per_seed(_count, [5], code=("runs",)) == [6]
    assert (tmp_path / "calls.txt").read_text().split() == ["5"]  # второй раз — из кэша
    monkeypatch.setattr(b, "code_version", lambda code: "другой код")
    b.per_seed(_count, [5], code=("runs",))
    assert (tmp_path / "calls.txt").read_text().split() == ["5", "5"]
    importlib.reload(brains)
