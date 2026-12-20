"""Вся жизнь переживает запись и чтение (ZEP-145): родился, прожил короткий день, записан, прочитан —
каждая часть и каждый навык те же по типам и числам, и мозг после чтения работает.

Навыки берутся из кода: всё, что runs/live растит через life.grow("голова/навык"), обязано быть в этой
жизни — новый навык попадает в проверку сам, забыть его нельзя."""

import re
from collections import deque
from functools import partial
from pathlib import Path

import numpy as np

from heads.binding import Words
from heads.consciousness import Voice
from runs.live import life as L
from runs.live.migrations import HEADS
from runs.live.pulse import Pulse
from ultrasound.dreams import room_day
from worlds.room3d import room as room3d

ROOT = Path(__file__).resolve().parents[2]
FAST = {"real": False, "body": False, "glade": False}


def grown_in_code():
    """Все «голова/навык», что живой режим растит в жизни (runs/live/*.py)."""
    text = "".join(p.read_text() for p in (ROOT / "runs" / "live").glob("*.py"))
    return set(re.findall(r'grow\(\s*"([a-z]+/[a-z]+)"', text))


def diff(a, b, where="жизнь"):
    """Где a и b расходятся по типу или числам: список мест (пусто — одно и то же)."""
    if type(a) is not type(b):
        return [f"{where}: {type(a).__name__} → {type(b).__name__}"]
    if isinstance(a, np.ndarray | np.generic):
        same = (
            a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b, equal_nan=a.dtype.kind in "fc")
        )
        return [] if same else [f"{where}: числа другие"]
    if isinstance(a, np.random.Generator):
        return [] if a.bit_generator.state == b.bit_generator.state else [f"{where}: генератор другой"]
    if isinstance(a, partial):
        return diff((a.func, a.args, a.keywords), (b.func, b.args, b.keywords), where)
    if isinstance(a, dict):
        out = diff(
            getattr(a, "default_factory", None), getattr(b, "default_factory", None), f"{where}.фабрика"
        )
        if set(a) != set(b):
            return [*out, f"{where}: ключи {sorted(map(str, set(a) ^ set(b)))}"]
        return out + [d for k in a for d in diff(a[k], b[k], f"{where}.{k}")]
    if isinstance(a, list | tuple | deque | set | frozenset):
        if isinstance(a, set | frozenset):
            a, b = sorted(a, key=repr), sorted(b, key=repr)
        if len(a) != len(b) or getattr(a, "maxlen", None) != getattr(b, "maxlen", None):
            return [f"{where}: длина {len(a)} → {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b, strict=True)) for d in diff(x, y, f"{where}[{i}]")]
    if hasattr(a, "__dict__") and not isinstance(a, type):
        return diff(vars(a), vars(b), where)
    if isinstance(a, float) and np.isnan(a) and np.isnan(b):
        return []
    return [] if a == b else [f"{where}: {a!r} → {b!r}"]


def test_whole_life_round_trip(tmp_path, monkeypatch):
    """Given жизнь родилась и прожила короткий день (такт голов, слова, голос, сны, ночь), When записана
    и прочитана, Then все части и навыки те же по типам и числам, навыки из кода все на месте, и родитель
    с головами работают после чтения."""
    monkeypatch.setattr(L, "room_day", partial(room_day, episodes=4, frames=16, **FAST))
    life = L.Life.open(tmp_path, 1001)
    L.birth(life, 1001)
    see = L.seeing(life)
    rng = np.random.default_rng(0)
    eyes = rng.integers(0, 255, (24, 2, 64, 64, 3), dtype=np.uint8)
    dim = see(eyes[:1].mean((1, 4)) / 255.0).shape[1]
    words = life.grow("consciousness/words", lambda: Words(dim, 1001))
    voice = life.grow("consciousness/voice", Voice)
    life.begin("s001")
    pulse = Pulse(life.parts["parent"], heads=life.parts)  # такт трёх голов (ZEP-141)
    for e in eyes:
        pulse.see(e)
        life.get("subconscious/dreamer").see(e)
    words.learn(["мяч"], see(eyes[:4].mean(1).mean(-1) / 255.0).mean(0))
    voice.babbled(rng.random((3, 4)), rng.random((3, 20)))
    life.clock = 6 * 60
    life.close_day()  # день, ночь, запись
    assert grown_in_code() <= {f"{h}/{s}" for h in HEADS for s in life.parts[h].skills}  # все навыки здесь

    again = L.Life.open(tmp_path, 1001)
    assert diff(life.parts, again.parts) == [] and again.days == life.days
    parent = again.parts["parent"]
    parent.learning = False
    Pulse(parent, heads=again.parts).see(eyes[0])  # головы шагают после чтения
    parent.reset()
    for e in eyes[:12]:
        parent.step(room3d.to_parent(e))  # SEEKING самого родителя — не KeyError
    assert parent.values
