"""Настоящие предметы 3D-комнаты (ZEP-98): сканы по списку и хешу, лежат, звучат, видны глазам."""

import numpy as np
import pytest

from worlds.postnatal import sound
from worlds.postnatal.concepts import CONCEPTS
from worlds.room3d import scans
from worlds.room3d.room import FPS, Room


@pytest.fixture(scope="module")
def fetched():
    return scans.fetch()  # закреплённый коммит, ~50 МБ в .cache/scans; повторно — секунды


def test_list_names_only_concepts_and_refuses_missing_or_broken(tmp_path, fetched):
    assert set(scans.SCANS) <= set(CONCEPTS)
    with pytest.raises(FileNotFoundError, match="не скачан"):
        scans.model("мишка", cache=tmp_path)
    folder, _ = scans.SCANS["мишка"]
    obj = tmp_path / "models" / folder / "model.obj"
    obj.parent.mkdir(parents=True)
    obj.write_text("v 0 0 0\n")
    with pytest.raises(FileNotFoundError, match="хеш"):
        scans.model("мишка", cache=tmp_path)
    assert len(fetched) == len(scans.SCANS)


def test_all_scans_lie_still_and_silent(fetched):
    room = Room(list(scans.SCANS), seed=1001, body=False)
    start = {n: room.where(n) for n in room.names}
    for _ in range(2 * FPS):
        room.step()
    assert room.hits == []
    assert float(np.abs(room.data.qvel).max()) < 1e-2
    for n in room.names:
        assert np.linalg.norm(room.where(n) - start[n]) < 0.02


def test_scan_drop_hits_floor_and_sounds(fetched):
    room = Room(["часы"], seed=1001, body=False)
    room.drop("часы", 0.3)
    for _ in range(2 * FPS):
        room.step()
    _, imp, who, other = room.hits[0]
    assert (who, other) == ("часы", "пол")
    assert imp > 100
    assert np.abs(sound.wave(room.hits, 2 * FPS, FPS)).max() > 0


def test_eyes_see_the_scan_and_real_false_gives_a_ball(fetched):
    real, ball = Room(["чашка"], seed=1001, body=False), Room(["чашка"], seed=1001, real=False, body=False)
    assert real.model.nmesh > 0
    assert ball.model.nmesh == 0
    a, b = real.raw(), ball.raw()
    assert np.abs(a.astype(int) - b.astype(int)).mean() > 0.5  # скан выглядит иначе, чем шар
