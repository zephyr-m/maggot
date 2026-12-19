"""22 понятия первых слов (prereg §6.1, CDI) как предметы мира после рождения.

Каждое понятие — свой силуэт из простых примитивов и свой материал. Силуэт задан полем
расстояний (SDF, signed distance field): меньше нуля внутри, больше нуля снаружи. Из одного
поля рисуется картинка (picture.py) и потом берётся грань «форма» (ZEP-22). Никаких готовых
картинок: только круги, прямоугольники и «капсулы» (отрезок с толщиной) в своих координатах.

Координаты понятия — в единицах его размера: предмет помещается в круг радиуса ~1, y вверх.
Материал задаёт яркость на кадре и физику (плотность, упругость, трение); звук удара по
материалу — следующий шаг (ZEP-22).
"""

from dataclasses import dataclass

import numpy as np

from worlds.postnatal.mother.words import WORDS


@dataclass(frozen=True)
class Material:
    name: str
    brightness: float  # яркость на кадре 0..1
    density: float  # масса на единицу площади (относительная)
    elasticity: float
    friction: float


MATERIALS = {
    "резина": Material("резина", 0.95, 1.0, 0.8, 0.9),
    "дерево": Material("дерево", 0.70, 0.8, 0.35, 0.7),
    "пластик": Material("пластик", 0.85, 0.6, 0.5, 0.5),
    "мех": Material("мех", 0.55, 0.3, 0.1, 0.9),
    "ткань": Material("ткань", 0.45, 0.2, 0.05, 0.9),
    "металл": Material("металл", 1.00, 2.5, 0.3, 0.4),
    "стекло": Material("стекло", 0.75, 1.5, 0.4, 0.3),
    "еда": Material("еда", 0.60, 0.7, 0.15, 0.8),
    "бумага": Material("бумага", 0.80, 0.4, 0.1, 0.8),
    "живое": Material("живое", 0.50, 0.5, 0.2, 0.8),
}


def circle(cx, cy, r):
    return ("c", cx, cy, r)


def box(cx, cy, hw, hh):
    return ("b", cx, cy, hw, hh)


def capsule(ax, ay, bx, by, r):
    return ("s", ax, ay, bx, by, r)


@dataclass(frozen=True)
class Concept:
    name: str
    parts: tuple  # примитивы, объединение
    material: str
    holes: tuple = ()  # примитивы, которые вырезаются (ручка чашки, циферблат)
    size: float = 1.0  # относительный размер в мире

    def sdf(self, x, y):
        """Расстояние со знаком до силуэта в точках (x, y) координат понятия."""
        d = np.min([_prim(p, x, y) for p in self.parts], axis=0)
        for h in self.holes:
            d = np.maximum(d, -_prim(h, x, y))
        return d

    @property
    def mat(self):
        return MATERIALS[self.material]


def _prim(p, x, y):
    kind, *a = p
    if kind == "c":
        cx, cy, r = a
        return np.hypot(x - cx, y - cy) - r
    if kind == "b":
        cx, cy, hw, hh = a
        qx, qy = np.abs(x - cx) - hw, np.abs(y - cy) - hh
        return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0)
    ax, ay, bx, by, r = a
    px, py, vx, vy = x - ax, y - ay, bx - ax, by - ay
    h = np.clip((px * vx + py * vy) / (vx * vx + vy * vy), 0, 1)
    return np.hypot(px - h * vx, py - h * vy) - r


_C = (
    Concept("мяч", (circle(0, 0, 0.8),), "резина"),
    Concept("кубик", (box(0, 0, 0.7, 0.7),), "дерево"),
    Concept(
        "машина",
        (
            box(0, 0.05, 0.95, 0.3),
            box(-0.1, 0.45, 0.45, 0.22),
            circle(-0.55, -0.4, 0.25),
            circle(0.55, -0.4, 0.25),
        ),
        "пластик",
        size=1.2,
    ),
    Concept(
        "мишка",
        (circle(0, -0.25, 0.6), circle(0, 0.45, 0.38), circle(-0.35, 0.8, 0.17), circle(0.35, 0.8, 0.17)),
        "мех",
    ),
    Concept(
        "кукла",
        (
            circle(0, 0.7, 0.25),
            box(0, 0.0, 0.3, 0.45),
            capsule(-0.15, -0.5, -0.15, -0.95, 0.1),
            capsule(0.15, -0.5, 0.15, -0.95, 0.1),
            capsule(-0.3, 0.3, -0.6, -0.1, 0.08),
            capsule(0.3, 0.3, 0.6, -0.1, 0.08),
        ),
        "ткань",
    ),
    Concept(
        "кот",
        (
            circle(0, -0.3, 0.5),
            circle(0, 0.4, 0.33),
            capsule(-0.28, 0.55, -0.22, 0.95, 0.09),
            capsule(0.28, 0.55, 0.22, 0.95, 0.09),
            capsule(0.45, -0.6, 0.85, 0.1, 0.08),
        ),
        "живое",
    ),
    Concept(
        "собака",
        (
            box(-0.1, -0.05, 0.6, 0.28),
            circle(0.65, 0.35, 0.3),
            capsule(0.85, 0.3, 1.0, 0.15, 0.12),
            capsule(-0.5, -0.3, -0.5, -0.9, 0.1),
            capsule(0.3, -0.3, 0.3, -0.9, 0.1),
            capsule(-0.7, 0.1, -0.95, 0.45, 0.07),
        ),
        "живое",
        size=1.2,
    ),
    Concept(
        "птичка",
        (
            circle(-0.1, -0.1, 0.42),
            circle(0.35, 0.3, 0.22),
            capsule(0.55, 0.3, 0.85, 0.22, 0.06),
            capsule(-0.45, -0.05, -0.9, 0.3, 0.1),
        ),
        "живое",
        size=0.7,
    ),
    Concept(
        "рыбка",
        (capsule(-0.35, 0, 0.45, 0, 0.35), capsule(-0.75, 0.35, -0.75, -0.35, 0.12)),
        "живое",
        size=0.8,
    ),
    Concept(
        "утка",
        (circle(-0.1, -0.3, 0.55), circle(0.4, 0.35, 0.3), capsule(0.65, 0.3, 0.95, 0.3, 0.1)),
        "резина",
    ),
    Concept("ложка", (circle(0, 0.55, 0.28), capsule(0, 0.3, 0, -0.95, 0.07)), "металл", size=0.8),
    Concept(
        "чашка",
        (box(-0.15, -0.1, 0.5, 0.55), circle(0.5, 0.0, 0.32)),
        "стекло",
        holes=(circle(0.5, 0, 0.16),),
    ),
    Concept(
        "бутылочка", (box(0, -0.25, 0.35, 0.65), box(0, 0.55, 0.16, 0.2), circle(0, 0.85, 0.13)), "пластик"
    ),
    Concept("яблоко", (circle(0, -0.1, 0.7), capsule(0, 0.55, 0.12, 0.95, 0.06)), "еда"),
    Concept(
        "банан",
        (
            capsule(-0.8, 0.35, -0.35, -0.25, 0.17),
            capsule(-0.35, -0.25, 0.35, -0.25, 0.17),
            capsule(0.35, -0.25, 0.8, 0.35, 0.17),
        ),
        "еда",
    ),
    Concept(
        "хлеб",
        (box(0, -0.25, 0.85, 0.35), circle(-0.4, 0.05, 0.42), circle(0.4, 0.05, 0.42)),
        "еда",
        size=1.1,
    ),
    Concept("книжка", (box(-0.45, 0, 0.4, 0.6), box(0.45, 0, 0.4, 0.6)), "бумага"),
    Concept(
        "шапка",
        (circle(0, -0.4, 0.75), box(0, -0.45, 0.9, 0.1), circle(0, 0.5, 0.16)),
        "ткань",
        holes=(box(0, -1.05, 1.0, 0.5),),  # купол без нижней половины круга
    ),
    Concept("ботинок", (box(-0.25, 0.1, 0.3, 0.6), box(0.15, -0.45, 0.75, 0.22)), "ткань"),
    Concept(
        "часы",
        (circle(0, 0, 0.8),),
        "металл",
        holes=(circle(0, 0, 0.62),),
    ),
    Concept(
        "лампа",
        (box(0, 0.55, 0.5, 0.28), capsule(0, 0.25, 0, -0.8, 0.07), box(0, -0.88, 0.42, 0.08)),
        "металл",
    ),
    Concept(
        "цветок",
        (
            circle(0, 0.55, 0.16),
            circle(0.3, 0.55, 0.17),
            circle(-0.3, 0.55, 0.17),
            circle(0, 0.85, 0.17),
            circle(0, 0.25, 0.17),
            capsule(0, 0.2, 0, -0.95, 0.06),
            circle(0.22, -0.45, 0.14),
        ),
        "живое",
        size=0.9,
    ),
)
CONCEPTS = {c.name: c for c in _C}
assert tuple(CONCEPTS) == WORDS, "понятия = 22 слова пререга, в том же порядке"
