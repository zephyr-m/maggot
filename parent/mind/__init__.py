"""Ум родительской метакогниции: явные, читаемые и правимые объекты поверх состояний родительской метакогниции.

Здесь живут потенциал внимания и выбор игры (salience.py, ZEP-28), правила с автором
(rules.py, ZEP-24), рабочая память (workspace.py) и такт, который проводит через себя
родительская метакогниция, голову, SEEKING, внимание и правила (cycle.py, ZEP-27)."""

from parent.mind.cycle import Cycle
from parent.mind.workspace import SLOTS, Chunk, Workspace

__all__ = ["SLOTS", "Chunk", "Cycle", "Workspace"]
