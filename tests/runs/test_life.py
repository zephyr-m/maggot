"""Одна жизнь Maggot (ZEP-118): весь мозг одним файлом, сессии продолжают его, 5 прошлых копий."""

import pickle

import numpy as np
import pytest

from heads.binding import Words
from heads.subconscious import Dreamer
from runs.live import life as L
from tests.heads.week36 import grown


class _Thing:
    def __init__(self):
        self.w = np.arange(6.0).reshape(2, 3)
        self.rng = np.random.default_rng(7)
        self.memory = [((1, 2), np.ones(3))]
        self.vocab = {"мяч": 0, 3: "три", (1, 2): None}
        self.n, self.level, self.tags = np.int64(5), 0.5, {"a", "b"}


def old_heads():
    """Три головы, как их писала жизнь до ZEP-140: без поля skills."""
    from heads.consciousness import Consciousness  # noqa: PLC0415
    from heads.meta import ConfidenceHead  # noqa: PLC0415
    from heads.subconscious import Subconscious  # noqa: PLC0415

    heads = {
        "metacognition": ConfidenceHead(),
        "subconscious": Subconscious(None),
        "consciousness": Consciousness(None),
    }
    for h in heads.values():
        del h.skills
    return heads


def with_heads(root, skills=None, seed=1001):
    """Жизнь с тремя пустыми головами (как после рождения, без утробы) и навыками skills {«голова/навык»: ...}."""
    from heads.consciousness import Consciousness  # noqa: PLC0415
    from heads.meta import ConfidenceHead  # noqa: PLC0415
    from heads.subconscious import Subconscious  # noqa: PLC0415

    life = L.Life(
        root,
        seed,
        {
            "metacognition": ConfidenceHead(),
            "subconscious": Subconscious(None),
            "consciousness": Consciousness(None),
        },
    )
    for name, part in (skills or {}).items():
        life.grow(name, lambda part=part: part)
    return life


def test_state_round_trip_keeps_numbers_rng_and_containers(tmp_path, monkeypatch):
    """Given объект с массивами, генератором и вложенными контейнерами, When пишу и читаю файл жизни,
    Then всё на месте и генератор продолжает ту же последовательность."""
    monkeypatch.setattr(L, "TRUSTED", (*L.TRUSTED, _Thing.__module__.split(".")[0]))
    thing = _Thing()
    L.write(tmp_path / "x.npz", {"thing": thing})
    back = L.read(tmp_path / "x.npz")["thing"]
    assert type(back) is _Thing and np.array_equal(back.w, thing.w)
    assert back.memory[0][0] == (1, 2) and np.array_equal(back.memory[0][1], np.ones(3))
    assert back.vocab == thing.vocab and back.n == 5 and back.tags == {"a", "b"}
    assert back.rng.random() == thing.rng.random()


def test_untrusted_class_is_refused(tmp_path):
    """Given дерево с чужим классом, When читаю, Then отказ, а не исполнение чужого кода."""
    with pytest.raises(L.LifeError):
        L.decode({"$type": "os:system"}, [])


def test_sessions_continue_one_life_and_keep_backups(tmp_path):
    """Given жизнь со словами, When две сессии подряд, Then вторая видит выученное в первой и журнал дней;
    после многих сохранений — ровно 5 прошлых копий; испорчен последний файл — берётся целая копия."""
    life = with_heads(tmp_path)
    head = life.grow("consciousness/words", lambda: Words(4, 1001))
    head.learn(["мяч"], np.ones(4))
    life.lived("s001", 20.0)
    life.save()
    again = L.Life.open(tmp_path, 1001)
    assert again.born and "мяч" in again.get("consciousness/words").vocab
    assert again.days == [{"day": 1, "session": "s001", "minutes": 20.0}]
    for i in range(2, 9):
        again.lived(f"s{i:03}", 1.0)
        again.save()
    names = sorted(p.name for p in (tmp_path / "life").iterdir())
    assert names == ["life.1.npz", "life.2.npz", "life.3.npz", "life.4.npz", "life.5.npz", "life.npz"]
    (tmp_path / "life" / "life.npz").write_bytes(b"broken")
    assert len(L.Life.open(tmp_path, 1001).days) == 7  # из life.1 — на день раньше
    with pytest.raises(L.LifeError):
        L.Life.open(tmp_path, 1002)  # жизнь одна: другой сид — не этот ребёнок


def test_birth_once_then_brain_answers_the_same(tmp_path, monkeypatch):
    """Given ещё не родился, When рождение и запись, Then в жизни родительская метакогниция, метакогниция,
    почки двух голов, зрение и тяга; прочитанный мозг отвечает так же; повторное рождение ничего не растит."""
    _, p38, meta, fit, _ = grown()
    frames = np.random.default_rng(0).random((400, 64, 64))  # больше, чем признаков SFA: без шумовой подмены
    monkeypatch.setattr(L, "brain", lambda seed: p38)
    monkeypatch.setattr(L, "heldout_womb", lambda seed: (fit, None))

    def day(seed):
        kid = Dreamer()
        for f in frames:
            kid.see(np.repeat((f * 255).astype(np.uint8)[None, :, :, None], 2, axis=0).repeat(3, axis=3))
        return kid.night()

    monkeypatch.setattr(L, "room_day", day)
    life = L.birth(L.Life(tmp_path, 1001), 1001)
    assert set(life.parts) == {"parent", "metacognition", "subconscious", "consciousness"}  # три головы
    assert set(life.parts["consciousness"].skills) == {"vision", "scene"}  # навыки — внутри голов (ZEP-140)
    assert set(life.parts["subconscious"].skills) == {"longing", "dreamer", "sleep"}
    life.save()
    back = L.Life.open(tmp_path, 1001)
    x = np.random.default_rng(1).random((3, len(meta.mu)))
    assert np.allclose(back.parts["metacognition"].prob(x), life.parts["metacognition"].prob(x))
    assert back.parts["consciousness"].bud(x[0])[0] == life.parts["consciousness"].bud(x[0])[0]
    see = back.get("consciousness/vision").see
    assert np.allclose(
        see(frames[:5]), life.get("consciousness/vision").see(frames[:5]), atol=1e-4
    )  # float32
    flat = np.random.default_rng(2).random((3, 256))  # глаза эталона — 16×16
    assert np.allclose(back.parts["parent"].space.infer(flat)[0], p38.space.infer(flat)[0])
    monkeypatch.setattr(L, "brain", lambda seed: pytest.fail("родился второй раз"))
    L.birth(back, 1001)


def test_old_words_head_moves_into_life(tmp_path):
    """Given голова слов до одной жизни (words_head.pkl), When сессия открывает жизнь, Then слова переезжают."""
    from runs import live  # noqa: PLC0415

    head = Words(4, 0)
    head.learn(["кот"], np.ones(4))
    (tmp_path / live.HEAD).write_bytes(pickle.dumps(head))
    life = L.Life.open(tmp_path, 1001)
    assert "кот" in live.legacy(life, live.HEAD).vocab
