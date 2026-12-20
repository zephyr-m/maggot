"""Шаги переноса жизни после правки кода (ZEP-119), как миграции базы данных (Alembic).

Жизнь помнит, сколько шагов к ней уже применено (`version`). При открытии применяются новые шаги
по порядку, на сыром дереве файла (до загрузки классов): так переименованный или переехавший класс
находится по старому имени. Шаг — функция `(tree, arrays) → (tree, arrays)` с докстрокой «что изменилось»;
номер шага — его место в STEPS (с 1). Старые шаги не правим и не удаляем: жизнь могла их ещё не пройти.

Когда шаг нужен: класс части переименован или переехал, у параметра стало меньше осей или чисел,
смысл чисел поменялся. Когда не нужен: формы те же, параметр вырос (Net2Net, `life.fit`), часть новая.
"""

HEADS = ("metacognition", "subconscious", "consciousness")  # три головы (закон трёх голов)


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


def skills_in_heads(tree, arrays):
    """Шаг 2 (ZEP-140, питч целостности, Г1 «как в утробе»): навыки жили рядом с головами частями
    «голова/навык»; теперь — внутри своей головы, в её поле skills. Числа те же, меняется только место."""
    fields = dict(tree["$d"])
    parts = fields.get("parts")
    if not isinstance(parts, dict) or "$d" not in parts:
        return tree, arrays
    keep, heads = [], {k: v for k, v in parts["$d"] if k in HEADS}
    for head in heads.values():
        head["d"].setdefault("skills", {"$d": []})
    for k, v in parts["$d"]:
        head, _, skill = k.partition("/") if isinstance(k, str) else (k, "", "")
        if not skill:
            keep.append([k, v])
            continue
        if head not in heads:
            raise ValueError(f"навык {k} без головы {head}: жизнь не родилась целиком")
        heads[head]["d"]["skills"]["$d"].append([skill, v])
    parts["$d"] = keep
    return tree, arrays


SEEKING = "parent.seeking:Seeking"
COUNTS = {"visits": "int", "lp": "float"}  # поля SEEKING — фабрики их словарей (parent/seeking.py, reset)


def _seekings(tree):
    if isinstance(tree, dict):
        if tree.get("$o") == SEEKING:
            yield tree
        for v in tree.values():
            yield from _seekings(v)
    elif isinstance(tree, list):
        for v in tree:
            yield from _seekings(v)


def seeking_defaults(tree, arrays):
    """Шаг 3 (ZEP-145, первое УЗИ живого 20.12): файл жизни писал defaultdict как обычный словарь, и у
    SEEKING родителя после чтения visits[регион] падал (KeyError). Счётчикам — их фабрики; окнам ошибок
    errs — окно deque той же длины (window). Числа те же."""
    for s in _seekings(tree):
        d = s["d"]
        for name, factory in COUNTS.items():
            if isinstance(d.get(name), dict) and "$d" in d[name] and "$dd" not in d[name]:
                d[name]["$dd"] = factory
        if isinstance(d.get("errs"), dict) and "$d" in d["errs"] and "$dd" not in d["errs"]:
            d["errs"]["$dd"] = {"deque": d.get("window")}
            d["errs"]["$d"] = [
                [k, {"$q": v.get("$l", []), "maxlen": d.get("window")}] for k, v in d["errs"]["$d"]
            ]
    return tree, arrays


STEPS = [
    vision_in_room,
    skills_in_heads,
    seeking_defaults,
]  # шаги по порядку; номер шага — место в списке с 1
