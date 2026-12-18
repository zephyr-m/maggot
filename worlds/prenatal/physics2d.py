"""Утроба: минимальный 2D-мир с физикой на Pymunk (https://www.pymunk.org).

Мир для «детства» родительской метакогниции: коробка со стенами и полом, агент-шарик и
несколько предметов. Предмет без опоры падает, о стену не пройти.
Интерфейс как у Gymnasium: reset() -> obs, step(action) -> obs, reward, done, info.

Действия (int): 0 стоять, 1 влево, 2 вправо, 3 прыжок (только на опоре).
Толчок извне (push) — импульс по агенту на следующем шаге, поверх его команды:
чужая сила, которую тело не заказывало (стимул для рефлексов, ZEP-30).
Наблюдение: [x, y, vx, vy агента, on_ground] + [x, y, vx, vy] каждого предмета,
координаты нормированы на размер мира.
"""

import numpy as np
import pymunk
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from pymunk.matplotlib_util import DrawOptions

W, H = 600.0, 400.0
DT = 1 / 60
SUBSTEPS = 4
ACTIONS = ("stay", "left", "right", "jump")


class PhysicsWorld:
    def __init__(self, n_objects=3, max_steps=500, seed=None, gravity=-900.0):
        self.n_objects = n_objects
        self.max_steps = max_steps
        self.gravity = gravity
        self.rng = np.random.default_rng(seed)
        self.space = None

    # ---------- построение ----------
    def _static_box(self):
        s = self.space.static_body
        segs = [((0, 0), (W, 0)), ((0, 0), (0, H)), ((W, 0), (W, H)), ((0, H), (W, H))]
        for a, b in segs:
            seg = pymunk.Segment(s, a, b, 2)
            seg.friction = 0.9
            self.space.add(seg)

    def _ball(self, x, y, r, mass):
        body = pymunk.Body(mass, pymunk.moment_for_circle(mass, 0, r))
        body.position = (x, y)
        shape = pymunk.Circle(body, r)
        shape.friction = 0.7
        shape.elasticity = 0.2
        self.space.add(body, shape)
        return body, shape

    def _crate(self, x, y, size, mass):
        body = pymunk.Body(mass, pymunk.moment_for_box(mass, (size, size)))
        body.position = (x, y)
        shape = pymunk.Poly.create_box(body, (size, size))
        shape.friction = 0.8
        self.space.add(body, shape)
        return body, shape

    def reset(self):
        self.space = pymunk.Space()
        self.space.gravity = (0, self.gravity)
        self._static_box()
        self.agent, self.agent_shape = self._ball(W / 2, 30, 15, 1.0)
        self.objects = []
        for _ in range(self.n_objects):
            x = float(self.rng.uniform(40, W - 40))
            y = float(self.rng.uniform(H / 2, H - 40))  # в воздухе: должен упасть
            self.objects.append(self._crate(x, y, 24, 2.0)[0])
        self.t = 0
        self.kick = (0.0, 0.0)
        return self.obs()

    # ---------- динамика ----------
    def on_ground(self):
        hits = self.space.shape_query(self.agent_shape)
        bottom = self.agent.position.y - self.agent_shape.radius
        for h in hits:
            for p in h.contact_point_set.points:
                if p.point_a.y <= bottom + 3 or p.point_b.y <= bottom + 3:
                    return True
        return bottom <= 3

    def push(self, impulse):
        """Толкнуть агента извне: импульс (ix, iy) ляжет на следующем шаге после команды."""
        self.kick = (self.kick[0] + impulse[0], self.kick[1] + impulse[1])

    def step(self, action):
        a = int(action)
        vx = self.agent.velocity.x
        if a == 1:
            vx = -200.0
        elif a == 2:
            vx = 200.0
        self.agent.velocity = (vx, self.agent.velocity.y)
        if a == 3 and self.on_ground():
            self.agent.apply_impulse_at_local_point((0, 450))
        if self.kick != (0.0, 0.0):  # чужая сила — после своей команды, её не перебить
            self.agent.apply_impulse_at_world_point(self.kick, self.agent.position)
            self.kick = (0.0, 0.0)
        for _ in range(SUBSTEPS):
            self.space.step(DT / SUBSTEPS)
        self.t += 1
        done = self.t >= self.max_steps
        return self.obs(), 0.0, done, {"t": self.t}

    def obs(self):
        a = self.agent
        v = [a.position.x / W, a.position.y / H, a.velocity.x / W, a.velocity.y / H, float(self.on_ground())]
        for b in self.objects:
            v += [b.position.x / W, b.position.y / H, b.velocity.x / W, b.velocity.y / H]
        return np.asarray(v, dtype=np.float32)

    def render_rgb(self, scale=1):
        """Кадр как массив HxWx3 (без pygame, через matplotlib без окна)."""
        fig = Figure(figsize=(6 * scale, 4 * scale), dpi=80)
        canvas = FigureCanvasAgg(fig)
        ax = fig.add_subplot()
        ax.set_xlim(0, W)
        ax.set_ylim(0, H)
        ax.set_aspect("equal")
        ax.axis("off")
        self.space.debug_draw(DrawOptions(ax))
        canvas.draw()
        return np.asarray(canvas.buffer_rgba())[..., :3].copy()
