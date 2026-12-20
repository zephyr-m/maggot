"""Перенос жизни после правки кода (ZEP-119): формы те же — как есть, выросло — Net2Net, иначе — стоп."""

import copy

import numpy as np
import pytest

from heads.binding import Words
from parent.parent import Parent
from runs.live import life as L
from runs.live import migrations
from tests.heads.week36 import SEED, grown
from tests.runs.test_life import old_heads, with_heads

DIM = 4


def _lived():
    head = Words(DIM, 0)
    for w, x in (("мяч", [1, 0, 0, 0]), ("кот", [0, 1, 0, 0]), ("мяч", [1, 0, 1, 0])):
        head.learn([w], np.array(x, float))
    return head


def test_grown_input_keeps_function_and_learning_goes_on(tmp_path, capsys):
    """Given слова выучены на сцене из 4 признаков, When в новом коде признаков 6, Then старое на месте,
    ответы на старые сцены те же (новые входы молчат), учёба продолжается, перенос назван в терминале."""
    life = with_heads(tmp_path, {"consciousness/words": _lived()})
    life.save()
    before = life.get("consciousness/words")
    again = L.Life.open(tmp_path, 1001)
    head = again.grow(
        "consciousness/words", lambda: pytest.fail("уже живёт"), fresh=lambda: Words(DIM + 2, 0)
    )
    assert head.W.shape == (DIM + 2, before.W.shape[1]) and np.array_equal(head.W[:DIM], before.W)
    old = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
    assert np.allclose(head.match("мяч", np.c_[old, np.zeros((2, 2))]), before.match("мяч", old))
    head.learn(["кот"], np.ones(DIM + 2))  # прожитая память уже новой формы — учёба не падает
    assert "Net2Net" in capsys.readouterr().out


def test_same_shapes_load_as_is_and_new_field_starts_from_zero():
    """Given родительская метакогниция при рождении, When образец того же кода, Then ничего не меняется;
    When в коде новое поле, Then оно берётся из образца, остальное прожитое на месте."""
    _, p38, *_ = grown()
    born, fresh = copy.deepcopy(p38), Parent(SEED)
    said = []
    assert L.fit(born, fresh, "parent", said) is born and said == []
    fresh.patience = np.zeros(3)  # «новое поле» нового кода
    L.fit(born, fresh, "parent", said)
    assert np.array_equal(born.patience, np.zeros(3)) and said == ["parent.patience: новое — с нуля"]
    assert np.array_equal(born.time.p["W1"], p38.time.p["W1"])
    fresh.time.p["W1"] = np.zeros((fresh.time.p["W1"].shape[0], fresh.time.p["W1"].shape[1] + 8))  # шире слой
    L.fit(born, fresh, "parent", said)
    assert born.time.p["W1"].shape[1] == p38.time.p["W1"].shape[1] + 8 and "Net2Net" in said[-1]


def test_shrunk_or_renamed_without_step_stops(tmp_path):
    """Given жизнь, When параметр стал меньше или класс пропал без шага переноса, Then LifeError, запуск стоит;
    When шаг переноса переименовывает класс, Then жизнь читается."""
    with pytest.raises(L.LifeError, match="нужен шаг переноса"):
        L.fit(_lived(), Words(DIM - 1, 0))
    path = tmp_path / "life.npz"
    L.write(path, {"version": 0, "seed": 1001, "parts": {"consciousness/words": _lived()}, "days": []})
    gone = "heads.binding:OldWords"
    renamed = lambda tree, arrays: (migrations.rename(tree, "heads.binding:Words", gone), arrays)  # noqa: E731
    with pytest.raises(L.LifeError, match="нужен шаг переноса"):
        L.read(path, steps=[renamed])
    back = lambda tree, arrays: (migrations.rename(tree, gone, "heads.binding:Words"), arrays)  # noqa: E731
    L.write(path, L.read(path, steps=[]) | {"version": 0})
    assert "мяч" in L.read(path, steps=[renamed, back])["parts"]["consciousness/words"].vocab
    L.write(path, {"version": 3, "seed": 1001, "parts": {}, "days": []})
    with pytest.raises(L.LifeError, match="код старее жизни"):
        L.read(path, steps=[])


def test_skills_move_inside_their_heads(tmp_path):
    """Given жизнь до ZEP-140 (навыки рядом с головами), When открывают, Then навыки — внутри своих голов,
    числа те же; голов ровно три; навык без головы — стоп, а не новая жизнь молча."""
    words = _lived()
    path = tmp_path / "life" / "life.npz"
    path.parent.mkdir()
    parts = old_heads() | {"consciousness/words": words, "subconscious/longing": 0.25}
    L.write(path, {"version": 1, "seed": 1001, "parts": parts, "days": []})
    back = L.Life.open(tmp_path, 1001)
    assert set(back.parts) == {"metacognition", "subconscious", "consciousness"}
    assert np.array_equal(back.get("consciousness/words").W, words.W)
    assert back.parts["subconscious"].skills == {"longing": 0.25} and back.parts["metacognition"].skills == {}
    L.write(path, {"version": 1, "seed": 1001, "parts": {"consciousness/words": words}, "days": []})
    for p in path.parent.glob("life.*.npz"):
        p.unlink()
    with pytest.raises(L.LifeError):
        L.Life.open(tmp_path, 1001)
