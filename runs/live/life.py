"""Одна жизнь Maggot (питч docs/pitches/life.md, ZEP-118): весь мозг одним файлом, сессии его продолжают.

Ребёнок рождается один раз: первый живой запуск растит мозг сида (родительская метакогниция из утробы,
метакогниция и почки двух голов, зрение после дня мира), дальше каждая сессия с мамой продолжает
того же малыша — слова, голос, тяга к маме остаются. Файл жизни — `data/mother/life/life.npz`
(не в git) и 5 прошлых копий `life.1.npz` … `life.5.npz`: испорчен последний — берём целую копию.

Хранение — не pickle, а «словарь состояния» (state dict, как `state_dict` в PyTorch): массивы numpy
в `.npz` и дерево частей в JSON рядом (`np.load(allow_pickle=False)` — чужой код из файла не исполнится).
Объект — его класс по имени (только из своих пакетов и научных библиотек) и поля; массив — ссылка на
массив в `.npz`. Перенос после правки кода (формы, Net2Net, шаги переноса) — ZEP-119.
"""

import importlib
import json
from pathlib import Path
from types import BuiltinFunctionType, FunctionType

import numpy as np

from heads.bud import bud
from heads.meta import ConfidenceHead
from heads.nest import Nest
from heads.subconscious import Longing
from parent.gestation import heldout_womb
from runs.brains import brain
from runs.experiments.vision import grown

LIFE = "life"  # папка жизни рядом с сессиями: data/mother/life/
FILE = "life.npz"
KEEP = 5  # прошлых копий
TRUSTED = ("parent", "heads", "spine", "worlds", "runs", "numpy", "sklearn", "sksfa", "scipy")


class LifeError(Exception):
    """Жизнь не прочесть или не сохранить — запуск останавливается, а не рожает нового молча."""


def _cls(name):
    module, _, qual = name.partition(":")
    if module.split(".")[0] not in TRUSTED:
        raise LifeError(f"класс {name} не из своих пакетов — не загружаю")
    obj = importlib.import_module(module)
    for part in qual.split("."):
        obj = getattr(obj, part)
    return obj


def _name(cls):
    return f"{cls.__module__}:{cls.__qualname__}"


def encode(x, arrays, where="мозг"):
    """Объект → дерево JSON; массивы складываются в arrays (список), в дереве — их номер."""
    if x is None or isinstance(x, bool | int | float | str):
        return x
    if isinstance(x, np.ndarray | np.generic):
        if np.asarray(x).dtype.hasobject:
            raise LifeError(f"{where}: массив объектов не сохраняю")
        arrays.append(np.asarray(x))
        return {"$a": len(arrays) - 1, "scalar": isinstance(x, np.generic)}
    if isinstance(x, list | tuple | set | frozenset):
        kind = {list: "$l", tuple: "$t", set: "$s", frozenset: "$f"}[type(x)]
        return {kind: [encode(v, arrays, f"{where}[{i}]") for i, v in enumerate(x)]}
    if isinstance(x, dict):
        return {"$d": [[encode(k, arrays, where), encode(v, arrays, f"{where}.{k}")] for k, v in x.items()]}
    if isinstance(x, np.random.Generator):
        return {"$rng": x.bit_generator.state}
    if isinstance(x, np.random.RandomState):
        return {"$rs": encode(x.get_state(), arrays, where)}
    if isinstance(x, np.dtype):
        return {"$dtype": x.str}
    if isinstance(x, type):
        return {"$type": _name(x)}
    if isinstance(x, FunctionType | BuiltinFunctionType):
        return {"$type": _name(x)}
    if hasattr(x, "__dict__"):
        return {"$o": _name(type(x)), "d": {k: encode(v, arrays, f"{where}.{k}") for k, v in vars(x).items()}}
    raise LifeError(f"{where}: не умею сохранить {type(x).__name__}")


_SEQ = {"$l": list, "$t": tuple, "$s": set, "$f": frozenset}


def decode(t, arrays):
    """Дерево JSON и массивы → объект."""
    if not isinstance(t, dict):
        return t
    if "$a" in t:
        a = arrays[t["$a"]]
        return a[()] if t["scalar"] else a
    for kind, make in _SEQ.items():
        if kind in t:
            return make(decode(v, arrays) for v in t[kind])
    if "$d" in t:
        return {_key(decode(k, arrays)): decode(v, arrays) for k, v in t["$d"]}
    if "$rng" in t:
        state = t["$rng"]
        g = np.random.Generator(getattr(np.random, state["bit_generator"])())
        g.bit_generator.state = state
        return g
    if "$rs" in t:
        rs = np.random.RandomState()
        rs.set_state(decode(t["$rs"], arrays))
        return rs
    if "$dtype" in t:
        return np.dtype(t["$dtype"])
    if "$type" in t:
        return _cls(t["$type"])
    cls = _cls(t["$o"])
    obj = cls.__new__(cls)
    obj.__dict__.update({k: decode(v, arrays) for k, v in t["d"].items()})
    return obj


def _key(k):
    return tuple(k) if isinstance(k, list) else k


def write(path, life):
    """Сохранить словарь частей: сначала во временный файл, потом подменить (сбой не портит жизнь)."""
    arrays = []
    tree = json.dumps(encode(life, arrays), ensure_ascii=False)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, tree=np.array(tree), **{f"a{i}": a for i, a in enumerate(arrays)})
    tmp.replace(path)


def read(path):
    with np.load(path, allow_pickle=False) as z:
        arrays = [z[f"a{i}"] for i in range(len(z.files) - 1)]
        return decode(json.loads(str(z["tree"])), arrays)


class Life:
    """Жизнь: части мозга по именам (`parent`, `consciousness/words`…), сид рождения и прожитые дни."""

    def __init__(self, root, seed, parts=None, days=None):
        self.dir, self.seed = Path(root) / LIFE, seed
        self.parts, self.days = parts or {}, days or []

    @classmethod
    def open(cls, root, seed):
        """Продолжить жизнь из root/life (последняя целая копия) или начать новую (ещё не родился)."""
        folder = Path(root) / LIFE
        for path in [folder / FILE, *(folder / f"life.{i}.npz" for i in range(1, KEEP + 1))]:
            if not path.exists():
                continue
            try:
                state = read(path)
            except (OSError, ValueError, KeyError, LifeError) as e:
                print(f"{path.name} не читается ({e}) — беру прошлую копию", flush=True)
                continue
            if state["seed"] != seed:
                raise LifeError(f"жизнь в {folder} — сида {state['seed']}, а запуск просит {seed}")
            return cls(root, seed, state["parts"], state["days"])
        return cls(root, seed)

    @property
    def born(self):
        return bool(self.parts)

    def grow(self, name, make):
        """Часть мозга name: прожитая, а если её ещё нет — вырастить make() (учится с нуля только она)."""
        if name not in self.parts:
            self.parts[name] = make()
        return self.parts[name]

    def lived(self, session, minutes):
        """Записать в журнал прожитую сессию."""
        self.days.append({"day": len(self.days) + 1, "session": str(session), "minutes": float(minutes)})

    def save(self):
        """Сохранить; прошлые KEEP копий сдвигаются (life.1 — самая свежая)."""
        self.dir.mkdir(parents=True, exist_ok=True)
        for i in range(KEEP - 1, 0, -1):
            older = self.dir / f"life.{i}.npz"
            if older.exists():
                older.replace(self.dir / f"life.{i + 1}.npz")
        if (self.dir / FILE).exists():
            (self.dir / FILE).replace(self.dir / "life.1.npz")
        write(self.dir / FILE, {"seed": self.seed, "parts": self.parts, "days": self.days})


def birth(life, seed):
    """Родиться (один раз за жизнь): мозг сида при рождении из кэша runs.brains, метакогниция на
    отложенной утробе и почки подсознания и сознания (как в вехе 1.5), зрение после дня мира (2.3)."""
    parent = life.grow("parent", lambda: brain(seed))
    if "metacognition" not in life.parts:
        fit, _ = heldout_womb(seed)
        nest = bud(Nest(parent, ConfidenceHead().fit(parent, fit)), parent, seed=seed)
        life.parts["metacognition"] = nest.meta
        life.parts["subconscious"] = nest.places["subconscious"]
        life.parts["consciousness"] = nest.places["consciousness"]
    life.grow("consciousness/vision", lambda: grown(seed))
    life.grow("subconscious/longing", Longing)
    return life
