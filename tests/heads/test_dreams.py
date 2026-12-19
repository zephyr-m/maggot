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
