"""Чекпоинты (ZEP-3): сессия Kaggle рвётся примерно через 12 часов.

Прогон режется на единицы (сид × веха). Готовая единица сразу пишется в файл
состояния; дорогое промежуточное состояние (обученная родительская метакогниция) сохраняется не реже
раза в EVERY секунд (по умолчанию 30 минут). При перезапуске готовые единицы
пропускаются, а родительская метакогниция берётся из чекпоинта.
"""

import pickle
import time
from pathlib import Path

EVERY = 30 * 60


class Checkpoint:
    def __init__(self, path, every=EVERY):
        self.path, self.every = Path(path), every
        self.state = {"done": {}, "blobs": {}}
        if self.path.exists():
            with self.path.open("rb") as f:
                self.state = pickle.load(f)
        self._last = time.monotonic()

    def done(self, unit):
        return unit in self.state["done"]

    def result(self, unit):
        return self.state["done"][unit]

    def finish(self, unit, value):
        self.state["done"][unit] = value
        self.save()

    def blob(self, key, make):
        """Дорогой объект (родительская метакогниция сида): из чекпоинта или собрать и сохранить по таймеру."""
        if key not in self.state["blobs"]:
            self.state["blobs"][key] = make()
            self.tick()
        return self.state["blobs"][key]

    def tick(self, force=False):
        if force or time.monotonic() - self._last >= self.every:
            self.save()

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        with tmp.open("wb") as f:
            pickle.dump(self.state, f)
        tmp.replace(self.path)  # атомарно: обрыв не портит чекпоинт
        self._last = time.monotonic()
