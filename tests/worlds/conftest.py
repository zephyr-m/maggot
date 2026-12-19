"""Общее для тестов миров: поляна 3D-мира (ZEP-104) скачана до тестов комнаты."""

import pytest

from worlds.room3d import meadow


@pytest.fixture(autouse=True, scope="module")
def _glade(request):
    if request.module.__name__.split(".")[-1].startswith("test_room3d"):
        meadow.fetch()  # закреплённые ассеты Poly Haven, ~45 МБ в .cache/meadow; повторно — сверка хешей
