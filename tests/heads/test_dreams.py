"""УЗИ снов (ZEP-68): сны эталона видно картинками; контроль — перемешанные оси образа."""

import numpy as np

from ultrasound import dreams


class _Parent:
    """Эталон-заглушка: образ утробы — 2 оси, картинка — пятно, место которого задают оси вместе."""

    r_mean = np.zeros(2)

    class space:  # noqa: N801 — как у parent.space
        W = np.random.default_rng(0).normal(size=(256, 2))

    def dream(self, n, rng):
        a = rng.normal(size=(4 * n, 1))
        Z = np.c_[a, a, a, a]  # оси связаны: во сне они идут вместе
        return Z, Z


def test_dreams_closer_to_real_than_shuffled(tmp_path):
    p = _Parent()
    rng = np.random.default_rng(1)
    real = (rng.normal(size=(200, 1)) @ np.ones((1, 2)) @ p.space.W.T).reshape(-1, 16, 16)
    seen, sheet = dreams.scan(p, real, rng, n=64)
    assert seen["realism_auc"] > 0.8
    assert dreams.pictures(np.zeros((3, 512))).shape == (3, 16, 16)
    dreams.sheet(tmp_path / "s.png", sheet)
    assert (tmp_path / "s.png").stat().st_size > 0


def test_room_dreams_mix_the_day_in_both_eyes(tmp_path):
    """Сны 3D-комнаты (ZEP-116): подсознание учит образ дня и снит из него двумя глазами 64×64."""
    from heads.subconscious import Dreamer  # noqa: PLC0415

    rng = np.random.default_rng(0)
    kid = Dreamer(axes=4)
    for _ in range(20):
        kid.see(rng.integers(0, 255, (2, 64, 64, 3), dtype=np.uint8))
    kid.night()
    out = kid.dream(5, rng)
    assert out.shape == (5, 2, 64, 64, 3) and out.dtype == np.uint8
    assert kid.dream(5, rng, shuffle=True).shape == out.shape


def test_room_day_sheet(tmp_path):
    from worlds.room3d import body  # noqa: PLC0415

    body.fetch()  # сканы качает CI перед тестами (python -m worlds.room3d.scans fetch)
    kid = dreams.room_day(7, episodes=2, frames=6, glade=False)
    assert len(kid.day) == 12 and kid.shape == (2, 64, 64, 3)
    metrics, rows = dreams.room_scan(kid, np.random.default_rng(1), n=8)
    assert 0 <= metrics["realism_auc"] <= 1
    assert rows["сны комнаты"].shape == (8, 64, 128, 3)  # левый | правый рядом
    dreams.sheet(tmp_path / "s.png", rows, dpi=40)
    assert (tmp_path / "s.png").exists()
