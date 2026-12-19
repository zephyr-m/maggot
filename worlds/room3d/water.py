"""Пруд (ZEP-104, решение Zephyr 19.12 «пруд с плавучестью»): одно плавает, другое тонет, плеск.

Жидкостей в MuJoCo нет, поэтому вода — две готовые вещи и простая сила:
- ямка пруда в полу — карта высот MuJoCo (hfield): чаша глубиной DEPTH, по краю пол ровный;
- гладь — прозрачный диск над ямкой, ни с чем не сталкивается;
- сила Архимеда по погружённому объёму и сопротивление воды (линейное + квадратичное, как
  у тел в вязкой среде; Fossen 2011, «Handbook of Marine Craft Hydrodynamics», гл. 6), которые
  кладутся в xfrc_applied тела на каждом шаге физики.
Объём тела — масса / плотность его материала (у скана масса и есть плотность × объём столкновений);
форма для погружения — шар того же объёма (сегмент шара под гладью). Материал легче воды
(мех, ткань, бумага, пластик, дерево…) плавает, тяжелее (металл, стекло) тонет.
"""

from dataclasses import dataclass

import numpy as np

RHO = 1000.0  # плотность воды, кг/м³ (плотность материала понятия × 1000 — в тех же единицах)
G = 9.81
LINEAR = 4.0  # линейное сопротивление на кг погружённой массы воды, 1/с
QUADRATIC = 0.8  # квадратичное сопротивление (Cd · площадь / объём), 1/м
SPIN = 0.002  # гашение вращения в воде, Н·м·с
STEP = 0.02  # шаг карты высот, м


@dataclass(frozen=True)
class Pond:
    """Пруд: центр (x, y) на полу, радиус и глубина чаши, м."""

    x: float = 0.9
    y: float = 1.0
    radius: float = 0.35
    depth: float = 0.12

    def inside(self, x, y, margin=0.0):
        return np.hypot(x - self.x, y - self.y) < self.radius + margin


def ground(pond, half):
    """Пол с ямкой пруда: высоты (n, n) от −depth до 0 на квадрате ±half, строки по y снизу вверх."""
    g = np.arange(-half, half + STEP / 2, STEP)
    x, y = np.meshgrid(g, g)
    r = np.hypot(x - pond.x, y - pond.y) / pond.radius
    return -pond.depth * np.clip(1.0 - r**2, 0.0, None)


def xml(pond, half):
    """Ассет карты высот и геометрии пола и глади для MJCF комнаты."""
    n = len(np.arange(-half, half + STEP / 2, STEP))
    asset = f'<hfield name="пол" nrow="{n}" ncol="{n}" size="{half} {half} {pond.depth} 0.05"/>'
    floor = f'<geom name="пол" type="hfield" hfield="пол" pos="0 0 {-pond.depth}" rgba="0.55 0.5 0.45 1"/>'
    surface = (
        f'<geom name="вода" type="cylinder" pos="{pond.x} {pond.y} -0.004" size="{pond.radius} 0.004" '
        'rgba="0.25 0.45 0.65 0.55" contype="0" conaffinity="0"/>'
    )
    return asset, floor + surface


def heights(pond, half):
    """Данные карты высот MuJoCo (0..1 от дна чаши до пола), построчно."""
    return (1.0 + ground(pond, half) / pond.depth).ravel()


def submerged(z, r):
    """Объём шара радиуса r с центром на высоте z под гладью z = 0 (сегмент шара)."""
    h = np.clip(r - z, 0.0, 2 * r)
    return np.pi * h**2 * (3 * r - h) / 3


def forces(pond, centers, velocities, spins, masses, densities):
    """Силы воды на тела: (n, 6) — сила и момент в центре масс (как data.xfrc_applied).

    centers, velocities, spins — (n, 3) центр масс, его скорость и угловая скорость; masses — кг;
    densities — плотность материала, кг/м³. Тело вне пруда — нули.
    """
    out = np.zeros((len(masses), 6))
    for i, (c, v, w, m, rho) in enumerate(zip(centers, velocities, spins, masses, densities, strict=True)):
        if not pond.inside(c[0], c[1]):
            continue
        r = (3 * m / (4 * np.pi * rho)) ** (1 / 3)
        vol = submerged(c[2], r)
        if vol <= 0:
            continue
        wet = RHO * vol  # масса вытесненной воды
        out[i, 2] = wet * G
        out[i, :3] -= wet * (LINEAR + QUADRATIC * np.linalg.norm(v)) * v
        out[i, 3:] = -SPIN * (vol / (4 / 3 * np.pi * r**3)) * w
    return out
