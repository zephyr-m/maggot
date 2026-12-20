"""Источник сцены — прежний 2D-мир (ZEP-92, `--flat`): живой режим без 3D-комнаты."""

from worlds.postnatal import world


class Flat:
    """Источник сцены — 2D-мир (ZEP-92): кадры эпизода целиком, признак — среднее зрения по ним."""

    def __init__(self, seed, see):
        self.seed, self.see, self.cache = seed, see, {}

    def _scene(self, ep):
        if ep.i not in self.cache:
            frames = world.scene(ep, seed=self.seed * 100 + ep.i).sharp  # глаза сознания 64×64 (ZEP-96)
            self.cache = {ep.i: (frames, self.see(frames).mean(0))}  # держим только текущий эпизод
        return self.cache[ep.i]

    def vec(self, ep):
        return self._scene(ep)[1]

    def show(self, ep, t, view):
        frames = self._scene(ep)[0]
        view.scene(frames[min(len(frames) - 1, int((t - ep.t0) * world.FPS))])

    def point(self, name):
        """В 2D-кадре смотреть некуда, кроме сцены: мамин взгляд не меняет ничего."""
        return False
