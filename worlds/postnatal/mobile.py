"""Мобиль над кроваткой (ZEP-84, питч «первые месяцы», шаг 3, Г3, Г5): «это сделал я».

Ориентир — опыт Rovee-Collier (1969): младенец 2–3 мес лежит в кроватке, ножка лентой привязана к
мобилю; толчок ножки качает мобиль, и толчков становится больше. Контроль — спаренный мобиль
(yoked control, Watson 1972): качается от толчков другого младенца, так же часто, но не от своей
ножки. Награды нет: мир только отвечает на движение.

Как: Gymnasium-среда Mobile-v0 (как Womb-v0), физика Pymunk. Игрушка из 22 понятий висит на
шарнире под планкой (маятник, затухание воздуха). Действие — команда тела из утробы (лепет:
«стоять» или движение); начало движения после «стоять» — толчок ножки. Привязан: толчок
своей ножки даёт игрушке импульс вбок. Спаренный: импульс приходит в такты чужих толчков
(options={"yoked": pushed}), свои толчки мобиль не трогают. Наблюдение — кадр 16×16, как в
мире после рождения (picture.frame). Сиды — dev; запечатанные не принимаются.
"""

from typing import ClassVar

import gymnasium as gym
import numpy as np
import pymunk
from gymnasium import spaces

from prereg.sealed import SEALED
from worlds.postnatal import picture
from worlds.postnatal.concepts import CONCEPTS
from worlds.postnatal.world import FPS, RADIUS, ROOM, SUB
from worlds.prenatal.babbling import N_ACTIONS, babble_actions

PIVOT = (0.5, 0.95)  # шарнир под планкой, доли комнаты
STRING = 0.4  # длина нити, доли комнаты: игрушка висит на высоте ~0,55
KICK = 0.3  # импульс толчка: скорость игрушки, долей комнаты в секунду
DAMPING = 0.5  # доля скорости, что остаётся за секунду (воздух): качание гаснет за ~3–4 с


class MobileEnv(gym.Env):
    """Кроватка с мобилем. tied — ножка привязана лентой; иначе мобиль спаренный."""

    metadata: ClassVar[dict] = {"render_modes": [], "render_fps": FPS}

    def __init__(self, tied=True, concept=None, noise=0.01):
        self.tied, self.concept, self.noise = tied, concept, noise
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.observation_space = spaces.Box(0.0, 1.5, (picture.SIZE, picture.SIZE), np.float32)

    def reset(self, *, seed=None, options=None):
        if seed in SEALED:
            raise ValueError(f"сид {seed} запечатан для подтверждения (prereg/sealed.py)")
        super().reset(seed=seed)
        self.eye = np.random.default_rng(None if seed is None else [seed, picture.SHARP])  # шум чёткого кадра
        opts = options or {}
        self.yoked = None if self.tied else np.asarray(opts.get("yoked", ()), bool)
        names = sorted(CONCEPTS)
        self.toy = CONCEPTS[self.concept or names[self.np_random.integers(len(names))]]
        self.space = pymunk.Space()
        self.space.damping = DAMPING
        r = RADIUS * self.toy.size * ROOM
        mass = self.toy.mat.density * np.pi * (r / ROOM) ** 2 * 100
        self.body = pymunk.Body(mass, pymunk.moment_for_circle(mass, 0, r))
        px, py = PIVOT[0] * ROOM, PIVOT[1] * ROOM
        self.body.position = (px, py - STRING * ROOM)
        self.space.gravity = (0, -900.0)
        self.space.add(self.body, pymunk.Circle(self.body, r))
        self.space.add(pymunk.PinJoint(self.space.static_body, self.body, (px, py), (0, 0)))
        self.t, self.last = 0, 0
        return self._frame(), {"pushed": False}

    def _thing(self):
        x, y = self.body.position
        return picture.Thing(self.toy, x / ROOM, y / ROOM, self.body.angle, RADIUS * self.toy.size)

    def _frame(self):
        return picture.frame([self._thing()], noise=self.noise, rng=self.np_random)

    def sharp(self):
        """Тот же кадр 64×64 для глаз сознания (ZEP-96); кадры 16×16 и их шум не меняются."""
        return picture.sharp([self._thing()], noise=self.noise, rng=self.eye)

    def step(self, action):
        kicked = int(action) != 0 and self.last == 0  # начало вспышки лепета
        self.last = int(action)
        pushed = kicked if self.tied else bool(self.t < len(self.yoked) and self.yoked[self.t])
        if pushed:
            side = 1.0 if self.np_random.random() < 0.5 else -1.0
            self.body.apply_impulse_at_local_point((side * self.body.mass * KICK * ROOM, 0))
        for _ in range(SUB):
            self.space.step(1 / (FPS * SUB))
        self.t += 1
        x = self.body.position.x / ROOM - PIVOT[0]
        return self._frame(), 0.0, False, False, {"pushed": pushed, "kicked": kicked, "swing": x}


gym.register(id="Mobile-v0", entry_point="worlds.postnatal.mobile:MobileEnv")


def day(seed, frames, yoked=None, concept=None):
    """День в кроватке под лепет ножки: yoked — такты толчков привязанного младенца (спаренный).

    -> {"frames": (T, 16, 16), "sharp": (T, 64, 64), "kicked": (T,), "pushed": (T,), "swing": (T,)}."""
    env = MobileEnv(tied=yoked is None, concept=concept)
    first, _ = env.reset(seed=seed, options={"yoked": yoked} if yoked is not None else None)
    acts = babble_actions(np.random.default_rng(seed), frames)
    out = {"frames": [first], "sharp": [], "kicked": [], "pushed": [], "swing": []}
    for a in acts:
        f, _, _, _, info = env.step(a)
        out["frames"].append(f)
        out["sharp"].append(env.sharp())
        for k in ("kicked", "pushed", "swing"):
            out[k].append(info[k])
    out["frames"] = np.array(out["frames"][1:])
    return {k: np.asarray(v) for k, v in out.items()}
