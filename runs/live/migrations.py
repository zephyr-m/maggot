"""Шаги переноса жизни после правки кода (ZEP-119), как миграции базы данных (Alembic).

Жизнь помнит, сколько шагов к ней уже применено (`version`). При открытии применяются новые шаги
по порядку, на сыром дереве файла (до загрузки классов): так переименованный или переехавший класс
находится по старому имени. Шаг — функция `(tree, arrays) → (tree, arrays)` с докстрокой «что изменилось»;
номер шага — его место в STEPS (с 1). Старые шаги не правим и не удаляем: жизнь могла их ещё не пройти.

Когда шаг нужен: класс части переименован или переехал, у параметра стало меньше осей или чисел,
смысл чисел поменялся. Когда не нужен: формы те же, параметр вырос (Net2Net, `life.fit`), часть новая.
"""


def rename(tree, old, new):
    """Класс old («модуль:Имя») теперь new — во всём дереве. Для шагов."""
    if isinstance(tree, dict):
        return {k: new if k in ("$o", "$type") and v == old else rename(v, old, new) for k, v in tree.items()}
    if isinstance(tree, list):
        return [rename(v, old, new) for v in tree]
    return tree


def _drop(tree, names):
    """Убрать части names из дерева жизни: при следующем запуске они вырастут заново (рождение их нет)."""
    fields = dict(tree["$d"])
    parts = fields.get("parts")
    if not isinstance(parts, dict) or "$d" not in parts:
        return tree
    parts["$d"] = [kv for kv in parts["$d"] if kv[0] not in names]
    return tree


def vision_in_room(tree, arrays):
    """Шаг 1 (ZEP-125, 20.12): зрение училось на 2D-мире и в 3D-комнате видело почти одно и то же,
    связка слов на нём «взорвалась» (nan). Зрение и слова учатся заново: зрение — на дне в 3D-комнате."""
    return _drop(tree, {"consciousness/vision", "consciousness/words"}), arrays


STEPS = [vision_in_room]  # шаги по порядку; номер шага — место в списке с 1
