"""Живой разговор в 3D-комнате (ZEP-100): два глаза «левый/правый», луч взгляда упирается в предмет."""

from types import SimpleNamespace

import numpy as np
import pytest

from runs import live
from tests.runs.test_life import with_heads
from tests.runs.test_live import _Mic, _Screen, _speech, _View, _Whisper
from worlds.postnatal.mother import schedule
from worlds.room3d import body


class _RoomView(_View):
    """Фальшивое окно 3D: запоминает глаза, позы, луч и предметы."""

    def room(self, eyes, poses, origin, point, things):
        assert eyes.shape == (2, 64, 64, 3) and eyes.dtype == np.uint8
        self.log.setdefault("room", []).append((poses, origin, point, things))

    def mother(self, where):
        self.log.setdefault("mother", []).append(where)


def test_live_in_room_shows_both_eyes_and_gaze_on_thing(tmp_path, monkeypatch):
    monkeypatch.setattr(live.world.World, "sync", True)  # микрофон теста быстрее жизни: каждый такт — кадр
    body.fetch()  # тело ToddlerBot (кэш): тест не зависит от порядка воркеров xdist
    eps = schedule.make(1001, 0.3)
    view = _RoomView()
    see = lambda fr: fr.reshape(len(fr), -1)  # noqa: E731 — пиксели вместо зрения 2.3
    source = live.Room3D(1001, see, real=False, glade=False)
    path = live.talk(
        tmp_path / "s001",
        1001,
        0.3,
        _Mic(eps),
        _Screen(),
        _Whisper(eps),
        view,
        see,
        _speech,
        source=source,
        life=with_heads(tmp_path),
    )
    assert path.exists() and (tmp_path / "life" / "life.npz").exists()
    shown = view.log["room"]
    assert len(shown) > 100 and view.log["scene"] == 0  # 3D вместо 2D-кадра
    poses, origin, point, things = shown[-1]
    (left, _), (right, _) = poses
    assert np.linalg.norm(left - right) == pytest.approx(0.04, abs=1e-3)  # глаза в 4 см
    assert np.allclose(origin, (left + right) / 2)  # луч — из середины между глазами
    first = next(e for e in eps if set(things) == set(e.concepts)).concepts[0]
    assert np.linalg.norm(point - things[first]) < 1e-6  # луч упирается в первый предмет
    assert view.log["expects"] >= len(eps) and view.log["bond"]  # всё из 2D-окна на месте


def test_rerun_logs_eyes_pinhole_and_gaze_arrow():
    rr = pytest.importorskip("rerun")
    rr.init("test", spawn=False)
    rec = rr.memory_recording()
    view = live.Rerun.__new__(live.Rerun)
    view.rr = rr
    eye = np.eye(3)
    poses = [(np.zeros(3), eye), (np.array([0.04, 0, 0]), eye)]
    view.room(np.zeros((2, 64, 64, 3), np.uint8), poses, np.zeros(3), np.ones(3), {"мяч": np.ones(3)})
    assert rec is not None
    import rerun.blueprint as rrb  # noqa: PLC0415

    assert live.Rerun._eyes(rrb) is not None


def test_mother_points_eyes_follow_and_word_feature_restarts():
    """Совместное внимание (ZEP-114): мама показала предмет — глаза на нём, признак эпизода заново."""
    body.fetch()
    eps = [e for e in schedule.make(1001, 3.0) if len(e.concepts) > 1]
    ep = eps[0]
    view = _RoomView()
    see = lambda fr: fr.reshape(len(fr), -1)  # noqa: E731
    source = live.Room3D(1001, see, real=False, glade=False)
    source.show(ep, ep.t0 + 0.5, view)
    assert view.log["mother"][-1] is None  # пока не показывала — метки нет
    assert not source.point("нет-такого")
    other = ep.concepts[1]
    assert source.point(other) and ep.i not in source.seen  # смотрит заново с этого мига
    source.show(ep, ep.t0 + 1.5, view)
    _, origin, point, things = view.log["room"][-1]
    assert np.allclose(view.log["mother"][-1], things[other])  # метка «мамин взгляд» у предмета
    aim = (point - origin) / np.linalg.norm(point - origin)
    to = (things[other] - origin) / np.linalg.norm(things[other] - origin)
    assert aim @ to > 0.99  # глаза перевелись на показанный предмет
    assert live.Flat(1001, see).point(other) is False  # в 2D смотреть некуда


def test_click_on_thing_gives_its_name():
    """Клик в окне (selection_change): имя из пути сущности комната/предметы/<имя>."""
    from runs.live.window import picked  # noqa: PLC0415

    item = lambda path, at=None: SimpleNamespace(type="entity", entity_path=path, position=at)  # noqa: E731
    view = SimpleNamespace(type="view", entity_path="")
    assert picked([item("/комната/предметы/мяч")]) == "мяч"
    assert picked([item("/комната/левый"), view]) is None
    assert picked([item("/комната/предметы/кот"), item("/комната/предметы/утка")]) == "утка"
    things = {"мяч": np.array([0.3, 0.0, 0.05]), "кот": np.array([-0.4, 0.2, 0.05])}
    assert picked([item("/комната/пол", [0.35, 0.05, 0.0])], things) == "мяч"  # клик рядом, по полу
    assert picked([item("/комната/пол", [1.5, 1.5, 0.0])], things) is None  # далеко от всех


def test_rerun_marks_mother_gaze_and_streams_to_browser():
    rr = pytest.importorskip("rerun")
    view = live.Rerun(room=True, web=True)
    view.mother(np.ones(3))
    view.mother(None)
    assert view.stream is not None and len(view.stream.read() or b"") > 0
    assert view.rr is rr
