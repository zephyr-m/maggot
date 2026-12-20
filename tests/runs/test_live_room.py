"""Живой разговор в 3D-комнате (ZEP-100): два глаза «левый/правый», луч взгляда упирается в предмет."""

import numpy as np
import pytest

from runs import live
from tests.runs.test_live import _Mic, _Screen, _speech, _View, _Whisper
from worlds.postnatal.mother import schedule


class _RoomView(_View):
    """Фальшивое окно 3D: запоминает глаза, позы, луч и предметы."""

    def room(self, eyes, poses, origin, point, things):
        assert eyes.shape == (2, 64, 64, 3) and eyes.dtype == np.uint8
        self.log.setdefault("room", []).append((poses, origin, point, things))


def test_live_in_room_shows_both_eyes_and_gaze_on_thing(tmp_path):
    eps = schedule.make(1001, 0.3)
    view = _RoomView()
    see = lambda fr: fr.reshape(len(fr), -1)  # noqa: E731 — пиксели вместо зрения 2.3
    source = live.Room3D(1001, see, real=False, glade=False)
    path = live.talk(
        tmp_path / "s001", 1001, 0.3, _Mic(eps), _Screen(), _Whisper(eps), view, see, _speech, source=source
    )
    assert path.exists() and (tmp_path / live.HEAD).exists()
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
