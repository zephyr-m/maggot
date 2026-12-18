"""Загрузчики IntPhys и Physion на поддельных данных того же вида (настоящие качает CI)."""
import importlib.util
import json
import os

import numpy as np
import pytest

from worlds import external

PIL = pytest.importorskip("PIL.Image")


def _fake_intphys(root, n_scenes=3, T=24):
    rng = np.random.default_rng(0)
    for b in ("O1", "O2", "O3"):
        for s in range(1, n_scenes + 1):
            for m in range(1, 5):
                possible = m <= 2
                d = os.path.join(root, "dev", b, f"{s:04d}", str(m))
                os.makedirs(os.path.join(d, "scene"))
                y = int(rng.integers(80, 200))
                for t in range(T):
                    img = np.full((288, 288, 3), 60, np.uint8)
                    x = 20 + 10 * t
                    if possible or t < T // 2:          # невозможное: предмет исчез
                        img[y:y + 30, x:x + 30] = 220
                    PIL.fromarray(img).save(os.path.join(d, "scene", f"scene_{t + 1:03d}.png"))
                with open(os.path.join(d, "status.json"), "w") as f:
                    json.dump({"header": {"is_possible": possible}, "frames": []}, f)


def test_to_womb_shape_and_background():
    rng = np.random.default_rng(0)
    fr = np.full((10, 256, 256, 3), 90, np.uint8)
    for t in range(10):
        fr[t, 100:130, 10 + 8 * t:40 + 8 * t] = 230
    c = external.to_womb(fr, rng)
    assert c.shape == (10, 16, 16) and c.dtype == np.float32
    assert c[:, 0, :].mean() < 0.1 < c.max()               # фон погашен, предмет виден


def test_intphys_pipeline(tmp_path):
    _fake_intphys(str(tmp_path))
    spec = importlib.util.spec_from_file_location(
        "external_eval", os.path.join(os.path.dirname(__file__), "..", "experiments", "external_eval.py"))
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    os.makedirs(tmp_path / "intphys")
    os.rename(tmp_path / "dev", tmp_path / "intphys" / "dev")
    ip = ev.intphys_cache(str(tmp_path))
    assert len(ip["keys"]) == 36 and ip["possible"].sum() == 18
    from trunk import Trunk, womb
    t = Trunk(1).fit(womb.womb_clips(1, n_env=20, n_events=40, n_drift=20, n_waves=20), space_epochs=5, time_epochs=10)
    sc = ev.intphys_scores(t, ip)
    assert sc["all"]["n_quadruplets"] == 9 and 0 <= sc["all"]["relative_acc_pp"] <= 100


def test_physion_clips(tmp_path):
    cv2 = pytest.importorskip("cv2")
    p = str(tmp_path / "a.mp4")
    w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), 30, (256, 256))
    for t in range(60):
        img = np.full((256, 256, 3), 50, np.uint8)
        img[100:140, 3 * t:3 * t + 40] = 255
        w.write(img)
    w.release()
    clips = external.physion_clips(str(tmp_path), 1, np.random.default_rng(0))
    assert len(clips) == 1 and clips[0].shape == (16, 16, 16)


def test_surprise_keeps_learning_flag():
    spec = importlib.util.spec_from_file_location(
        "external_eval", os.path.join(os.path.dirname(__file__), "..", "experiments", "external_eval.py"))
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    from trunk import Trunk
    t = Trunk(0)
    ev.surprise(t, np.zeros((6, 16, 16), np.float32))
    assert t.learning
