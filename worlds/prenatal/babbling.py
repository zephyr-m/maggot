"""Моторный лепет плода (motor babbling) и эфферентная копия (ZEP-21, спека §12).

Плод шевелится без цели: спонтанные «общие движения» идут вспышками с паузами
(de Vries, Visser & Prechtl 1982; Prechtl 1990).
Мозг при этом получает копию собственной команды (эфферентную копию,
von Holst & Mittelstaedt 1950; Sperry 1950) и сверяет её с ощущением.

Здесь лепет = случайные вспышки готовых примитивов Womb-v0
(0 стоять, 1 влево, 2 вправо, 3 толчок вверх), никакой политики и награды:
  * пауза: несколько шагов «стоять»;
  * вспышка: случайный примитив держится несколько шагов подряд.
Выбора действия до рождения нет (спека §5): лепет только кормит канал
«команда → ощущение».

Канал эфферентной копии на шаг t:
  command[t]  — one-hot отданной команды (копия, 4);
  sensed[t]   — проприоцепция: смещение агента dx, dy (в долях мира) и опора;
  frames[t]   — кадр 16×16 «через живот», как в Womb-v0 obs_mode="pixels".

Тело (Body) идёт шаг за шагом, поэтому в его петлю можно встать: слой рефлексов
(spine/reflex.py, ZEP-30) получает ощущение на том же шаге и подменяет команду.

Петля тела (порт, ZEP-44): мир не знает, кто в неё встал, и не импортирует его
(worlds ← spine). Петля — объект с тремя методами:
  reset()               — новый эпизод;
  motor(command)        — команда сверху → команда в тело (может её подавить);
  sense(command, sensed) → вектор «что почувствовал» на этом шаге (уходит наверх как есть).
Её выдаёт спинной мозг плода (spine.reflex.fetal_arc), встраивает путь вынашивания
(parent.gestation.womb_of).
"""

import gymnasium as gym
import numpy as np

import worlds.prenatal.womb_env  # noqa: F401  регистрирует Womb-v0
from worlds.prenatal.physics2d import ACTIONS, H, W

N_ACTIONS = len(ACTIONS)


def babble_actions(rng, n_steps, rest=(2, 8), burst=(2, 6)):
    """Последовательность команд: пауза из «стоять», затем вспышка одного примитива."""
    out = []
    while len(out) < n_steps:
        out += [0] * int(rng.integers(*rest))
        out += [int(rng.integers(1, N_ACTIONS))] * int(rng.integers(*burst))
    return np.asarray(out[:n_steps], dtype=np.int64)


class Body:
    """Тело плода в Womb-v0, шаг за шагом: команда → (ощущение, кадр).

    Ощущение на шаг — проприоцепция (dx, dy в долях мира, опора). skip — шагов среды
    на шаг тела (команда держится skip шагов, смещение суммируется). push — толчок извне:
    чужая сила, которой нет в копии команды (стимул рефлекса, ZEP-30)."""

    def __init__(self, rng, max_steps, n_objects=3, noise=0.02, skip=1):
        self.env = gym.make(
            "Womb-v0", obs_mode="pixels", n_objects=n_objects, noise=noise, max_steps=max_steps
        )
        self.frame, _ = self.env.reset(seed=int(rng.integers(2**31)))
        self.world = self.env.unwrapped.world
        self.skip = skip

    def push(self, impulse):
        """Толкнуть тело извне импульсом (ix, iy); ляжет на следующем шаге."""
        self.world.push(impulse)

    def step(self, action):
        x0, y0 = self.world.agent.position
        for _ in range(self.skip):
            self.frame, *_ = self.env.step(int(action))
        x1, y1 = self.world.agent.position
        sensed = np.array([(x1 - x0) / W, (y1 - y0) / H, float(self.world.on_ground())], np.float32)
        return sensed, self.frame

    def close(self):
        self.env.close()


def babble(rng, n_steps, n_objects=3, noise=0.02, skip=1, pushes=None, loop=None):
    """Один эпизод лепета в Womb-v0. Возвращает dict(actions, command, sensed, frames, felt).

    skip: шагов среды на кадр; в утробе родительской метакогниции skip=3, как у клипов Womb-v0.
    pushes — {шаг: импульс (ix, iy)}: толчки извне перед этим шагом (стимул рефлекса).
    loop — петля тела (см. выше) или None: тело слушает лепет напрямую.
    actions — что заказал лепет; command — копия команды, ушедшей в тело (после петли);
    felt — что петля отдала наверх на каждом шаге (None без петли)."""
    pushes = pushes or {}
    body = Body(rng, n_steps * skip + 1, n_objects, noise, skip)
    actions = babble_actions(rng, n_steps)
    sent = actions.copy()
    sensed = np.empty((n_steps, 3), np.float32)
    frames = np.empty((n_steps, *body.frame.shape), np.float32)
    felt = []
    if loop is not None:
        loop.reset()
    for t, a in enumerate(actions):
        if t in pushes:
            body.push(pushes[t])
        if loop is not None:
            sent[t] = loop.motor(int(a))
        sensed[t], frames[t] = body.step(sent[t])
        if loop is not None:
            felt.append(loop.sense(int(sent[t]), sensed[t]))
    body.close()
    return {
        "actions": actions,
        "command": np.eye(N_ACTIONS, dtype=np.float32)[sent],
        "sensed": sensed,
        "frames": frames,
        "felt": np.array(felt, np.float32) if loop is not None else None,
    }


def efference_clips(rng, n, length=16, n_objects=3):
    """n клипов канала эфферентной копии (каждый — отдельный эпизод лепета)."""
    return [babble(rng, length, n_objects) for _ in range(n)]


class EfferenceComparator:
    """Сверка команды с ощущением: прямая модель (своя линейная на каждую команду, ridge)
    (копия команды[t], ощущение[t-1]) → ожидаемое ощущение[t] (реафферентация).
    Прошлое ощущение нужно: тело по инерции едет и после «стоять», а у стены стоит.
    Ошибка = ощущение минус ожидание. Малая: «это сделал я»;
    большая: внешнее событие (толкнули, упал предмет)."""

    @staticmethod
    def _x(command, sensed):
        prev = np.vstack([np.zeros((1, sensed.shape[1]), np.float32), sensed[:-1]])
        prev = np.hstack([prev, np.ones((len(prev), 1), np.float32)])
        return (command[:, :, None] * prev[:, None, :]).reshape(len(command), -1)  # своя модель на команду

    def fit(self, command, sensed, ridge=1e-6):
        X = self._x(command, sensed)
        self.Wt = np.linalg.solve(X.T @ X + ridge * np.eye(X.shape[1]), X.T @ sensed)
        return self

    def predict(self, command, sensed):
        """Ожидаемое ощущение[t] по команде[t] и ощущению[t-1]."""
        return self._x(command, sensed) @ self.Wt

    def mismatch(self, command, sensed):
        """Ошибка сверки на шаг: норма (ощущение − ожидание) по dx, dy."""
        return np.linalg.norm((sensed - self.predict(command, sensed))[:, :2], axis=1)
