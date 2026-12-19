"""Мир после рождения, канал картинки (ZEP-73): 22 понятия рисуются по имени и делают событие."""

import ast
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

from prereg.sealed import CONFIRM_SEEDS
from worlds.postnatal import mobile, picture, world
from worlds.postnatal.concepts import CONCEPTS
from worlds.postnatal.mother import schedule
from worlds.postnatal.mother.words import WORDS

ROOT = Path(__file__).resolve().parents[2]


def test_concepts_are_the_22_words_each_with_own_silhouette():
    assert tuple(CONCEPTS) == WORDS
    things = [picture.Thing(c, 0.5, 0.5, 0.0, 0.35) for c in CONCEPTS.values()]
    masks = np.array([picture.coverage(t).ravel() for t in things])
    d = np.abs(masks[:, None] - masks[None]).sum(-1)
    np.fill_diagonal(d, np.inf)
    assert d.min() > 1.0  # любые два силуэта отличаются больше чем на пиксель


def test_linear_probe_tells_22_concepts_apart():
    """Сдвиг, поворот, масштаб, шум — зонд по пикселям всё равно различает понятия (шанс 1/22)."""
    rng = np.random.default_rng(0)
    X, y = [], []
    for i, c in enumerate(CONCEPTS.values()):
        for _ in range(30):
            jit = rng.uniform(-0.15, 0.15, 2)
            t = picture.Thing(c, *(0.5 + jit), rng.uniform(-0.3, 0.3), rng.uniform(0.25, 0.35) * c.size)
            X.append(picture.frame([t], rng=rng).ravel())
            y.append(i)
    acc = cross_val_score(LogisticRegression(max_iter=2000), np.array(X), np.array(y), cv=3).mean()
    assert acc > 0.3


def test_falling_ball_hits_the_floor():
    sc = world.scene(("мяч",), "падает", 4, seed=1)
    y = sc.track[:, 0, 1]
    assert y[0] > 0.8 and y[-1] < 0.3
    assert any(h[2] == "мяч" and h[3] == "пол" and h[1] > 1000 for h in sc.hits)
    assert sc.frames.shape == (4 * world.FPS, picture.SIZE, picture.SIZE)


def _hidden(sc):
    """Виден ли первый предмет на последнем кадре: есть пиксели его яркости вне ширмы."""
    x, y, a = sc.track[-1, 0]
    c = CONCEPTS[sc.concepts[0]]
    cov = picture.coverage(picture.Thing(c, x, y, a, world.RADIUS * c.size))
    x0, y0, x1, y1 = world.SCREEN
    g = (np.arange(picture.SIZE) + 0.5) / picture.SIZE
    X, Y = np.meshgrid(g, 1 - g)
    behind = (x0 <= X) & (x1 >= X) & (y0 <= Y) & (y1 >= Y)
    return cov[~behind].sum() < 0.5


def test_hide_and_peek():
    assert _hidden(world.scene(("мяч",), "прячется", 6, seed=2))
    assert not _hidden(world.scene(("мяч",), "выглядывает", 6, seed=2))


def test_episode_of_schedule_is_a_scene_and_deterministic():
    ep = schedule.make(7, 1)[0]
    a, b = world.scene(ep, seed=7), world.scene(ep, seed=7)
    assert a.concepts == ep.concepts and a.event == ep.event
    assert np.array_equal(a.frames, b.frames)


def test_every_event_runs():
    for ev in schedule.EVENTS:
        sc = world.scene(("кот", "мяч"), ev, 2, seed=3)
        assert np.isfinite(sc.frames).all() and sc.track.shape[1] == 2


def test_sealed_seeds_refused():
    with pytest.raises(ValueError):
        world.scene(("мяч",), "лежит", 1, seed=CONFIRM_SEEDS[0])


def test_no_ready_media():
    """Всё своё: в мире после рождения нет готовых картинок, видео и MuJoCo (§11)."""
    banned = {"mujoco", "PIL", "imageio", "cv2", "torchvision"}
    for f in (ROOT / "worlds" / "postnatal").glob("*.py"):
        tree = ast.parse(f.read_text())
        names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        names |= {
            n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module
        }
        assert not names & banned, f


def test_hit_is_heard_louder_when_harder_and_silence_is_silent():
    """ZEP-75: в кадр удара звук есть, сильнее удар — громче; без ударов тишина."""
    sc = world.scene(("мяч",), "падает", 4, seed=1)
    hits = sorted((h for h in sc.hits if h[1] > 100), key=lambda h: h[0])
    loud = [float(sc.sound[h[0]].sum()) for h in hits]
    assert loud[0] > 1.0 and loud[0] > loud[-1]  # первый удар сильнее отскоков
    assert float(sc.sound[: hits[0][0]].sum()) == 0.0  # до удара тихо


def test_timbre_depends_on_material():
    """Металл звенит выше и дольше, ткань — глухо."""

    def first_hit(name):
        sc = world.scene((name,), "падает", 3, seed=1)
        k = next(h[0] for h in sc.hits if h[1] > 100)
        return sc.sound[k], sc.sound[k + 3]

    (spoon, spoon_later), (hat, hat_later) = first_hit("ложка"), first_hit("шапка")
    centre = np.arange(len(spoon))
    assert (spoon * centre).sum() / spoon.sum() > (hat * centre).sum() / hat.sum()
    assert spoon_later.sum() > hat_later.sum()


def test_shape_is_signed_distance_and_sees_behind_screen():
    sc = world.scene(("мяч",), "прячется", 6, seed=2)
    x, y, _ = sc.track[-1, 0]
    r, c = int((1 - y) * 16), int(x * 16)
    assert sc.shape[-1, r, c] < 0 < sc.shape[-1, 0, 0]  # внутри мяча < 0, в углу > 0
    assert _hidden(sc)  # на картинке мяча не видно, а форму чувствуем


def test_three_channels_share_time_and_drop_one():
    sc = world.scene(("кот", "мяч"), "катится", 3, seed=4)
    ch = sc.channels()
    assert len({len(v) for v in ch.values()}) == 1
    dropped = sc.channels(drop=("sound",))
    assert not dropped["sound"].any()
    assert np.array_equal(dropped["picture"], ch["picture"]) and np.array_equal(dropped["shape"], ch["shape"])


def test_sharp_frame_is_the_same_scene_at_64():
    """Глаза сознания (ZEP-96): чёткий кадр 64×64 — та же сцена; сжатый в 16×16, он ≈ кадр эталона."""
    sc = world.scene(("мяч",), "катится", 2.0, seed=5)
    assert sc.sharp.shape == (len(sc.frames), picture.SHARP, picture.SHARP)
    pooled = sc.sharp.reshape(len(sc.sharp), 16, 4, 16, 4).mean((2, 4))
    assert np.abs(pooled - sc.frames).max() < 0.1  # разница — только шум
    assert np.array_equal(world.scene(("мяч",), "катится", 2.0, seed=5).frames, sc.frames)
    day = mobile.day(5, 20, concept="мяч")
    assert day["sharp"].shape == (20, picture.SHARP, picture.SHARP)
