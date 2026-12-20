"""Одна жизнь Maggot (питч docs/pitches/life.md, ZEP-118): весь мозг одним файлом, сессии его продолжают.

Ребёнок рождается один раз: первый живой запуск растит мозг сида (родительская метакогниция из утробы,
метакогниция и почки двух голов, зрение после дня мира), дальше каждая сессия с мамой продолжает
того же малыша — слова, голос, тяга к маме остаются. Файл жизни — `data/mother/life/life.npz`
(не в git) и 5 прошлых копий `life.1.npz` … `life.5.npz`: испорчен последний — берём целую копию.

Хранение — не pickle, а «словарь состояния» (state dict, как `state_dict` в PyTorch): массивы numpy
в `.npz` и дерево частей в JSON рядом (`np.load(allow_pickle=False)` — чужой код из файла не исполнится).
Объект — его класс по имени (только из своих пакетов и научных библиотек) и поля; массив — ссылка на
массив в `.npz`.

Перенос после правки кода (ZEP-119, гипотеза Г2 питча: «тот же мозг» — те же формы параметров):
  * сначала новые шаги переноса runs/live/migrations.py (как миграции Alembic) на сыром дереве;
  * часть со свежим образцом из нового кода (`grow(..., fresh=)`) сверяется с ним поле за полем:
    формы те же — как есть; параметр вырос — Net2Net-расширение (Chen et al. 2016): прожитые числа
    на месте, новые нейроны и входы — нули, молчат, функция не меняется; ось, которая в образце
    пустая (память, растёт сама), не сверяется; нового поля нет в жизни — берётся из образца;
  * выросли входы параметра (первая ось) — память о прожитом в списках той же части дополняется нулями
    (новых признаков тогда не было);
  * стало меньше, класс пропал или жизнь новее кода — LifeError «нужен шаг переноса»: запуск стоит.
"""

import importlib
import json
import logging
import shutil
import threading
import time
from collections import defaultdict, deque
from functools import partial
from pathlib import Path
from types import BuiltinFunctionType, FunctionType

import numpy as np

from heads.bud import bud
from heads.meta import ConfidenceHead
from heads.nest import Nest
from heads.subconscious import Dreamer, Longing, Sleep
from heads.vision import Vision
from parent.gestation import heldout_womb
from parent.parent import Parent
from runs.brains import brain
from runs.live.migrations import STEPS
from ultrasound.dreams import room_day

NIGHT_STEPS = 12  # шагов ночного проигрывания пар дня в связке слов (гипотеза Г4 питча)
SEEN_EVERY = 1.0  # с: кадр дня глаз — в образ дня подсознания (сны), не чаще (память)
LIFE = "life"  # папка жизни рядом с сессиями: data/mother/life/
FILE = "life.npz"
MIN_DAY = 5.0  # мин: короче сессия днём жизни не считается — пробный запуск его не старит (Г3, Zephyr 20.12)
KEEP = 5  # прошлых копий: последние сохранения (каждое слово) и, отдельно, последние дни
DAYS = "days"  # копии по дням (ротация «дед — отец — сын»): life/days/day-<n>.npz
DAY = "day.f32"  # кадры дня для снов — не в файле жизни, а дописываются сюда (диск Б1, ZEP-138)
TRUSTED = ("parent", "heads", "spine", "worlds", "runs", "numpy", "sklearn", "sksfa", "scipy")


log = logging.getLogger("maggot")  # тревога (ZEP-137)


class LifeError(Exception):
    """Жизнь не прочесть или не сохранить — запуск останавливается, а не рожает нового молча."""


def _cls(name):
    module, _, qual = name.partition(":")
    if module.split(".")[0] not in TRUSTED:
        raise LifeError(f"класс {name} не из своих пакетов — не загружаю")
    try:
        obj = importlib.import_module(module)
        for part in qual.split("."):
            obj = getattr(obj, part)
    except (ImportError, AttributeError) as e:
        raise LifeError(
            f"класса {name} в коде больше нет — нужен шаг переноса в runs/live/migrations.py"
        ) from e
    return obj


def _name(cls):
    return f"{cls.__module__}:{cls.__qualname__}"


FACTORY = {f.__name__: f for f in (int, float, list, dict, set)}  # фабрики defaultdict, что пишутся по имени


def _factory(f, where):
    """Фабрика defaultdict → JSON: имя встроенного типа или {"deque": maxlen} (окна SEEKING, ZEP-145)."""
    if f in FACTORY.values():
        return f.__name__
    if isinstance(f, partial) and f.func is deque and not f.args and set(f.keywords) <= {"maxlen"}:
        return {"deque": f.keywords.get("maxlen")}
    raise LifeError(f"{where}: фабрику словаря {f!r} не сохраняю")


def _unfactory(t):
    return partial(deque, maxlen=t["deque"]) if isinstance(t, dict) else FACTORY[t]


def encode(x, arrays, where="мозг"):
    """Объект → дерево JSON; массивы складываются в arrays (список), в дереве — их номер."""
    if x is None or (isinstance(x, bool | int | float | str) and not isinstance(x, np.generic)):
        return x  # np.float64 — тоже float, но пишется числом numpy: тип после чтения тот же (ZEP-145)
    if isinstance(x, np.ndarray | np.generic):
        if np.asarray(x).dtype.hasobject:
            raise LifeError(f"{where}: массив объектов не сохраняю")
        if np.asarray(x).dtype.kind in "fc" and not np.isfinite(x).all():
            raise LifeError(f"{where}: в мозге nan или inf — не записываю, на диске прошлая целая жизнь")
        arrays.append(np.asarray(x))
        return {"$a": len(arrays) - 1, "scalar": isinstance(x, np.generic)}
    if isinstance(x, list | tuple | set | frozenset):
        kind = {list: "$l", tuple: "$t", set: "$s", frozenset: "$f"}[type(x)]
        return {kind: [encode(v, arrays, f"{where}[{i}]") for i, v in enumerate(x)]}
    if isinstance(x, deque):
        return {"$q": [encode(v, arrays, f"{where}[{i}]") for i, v in enumerate(x)], "maxlen": x.maxlen}
    if isinstance(x, dict):
        d = {"$d": [[encode(k, arrays, where), encode(v, arrays, f"{where}.{k}")] for k, v in x.items()]}
        if isinstance(x, defaultdict):  # без фабрики после чтения — KeyError (SEEKING у родителя, ZEP-145)
            d["$dd"] = _factory(x.default_factory, where)
        return d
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
    if "$q" in t:
        return deque((decode(v, arrays) for v in t["$q"]), maxlen=t["maxlen"])
    if "$d" in t:
        d = {_key(decode(k, arrays)): decode(v, arrays) for k, v in t["$d"]}
        return defaultdict(_unfactory(t["$dd"]), d) if "$dd" in t else d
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
    _put(path, _pack(life))


def _pack(life):
    """Словарь частей → (дерево JSON, массивы); nan, чужой класс — LifeError до всякой записи."""
    arrays = []
    return json.dumps(encode(life, arrays), ensure_ascii=False), arrays


def _put(path, packed):
    tree, arrays = packed
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, tree=np.array(tree), **{f"a{i}": a for i, a in enumerate(arrays)})
    tmp.replace(path)


def read(path, steps=STEPS):
    """Прочесть жизнь; новые шаги переноса — до загрузки классов (тогда старые имена ещё находятся)."""
    with np.load(path, allow_pickle=False) as z:
        arrays = [z[f"a{i}"] for i in range(len(z.files) - 1)]
        tree = json.loads(str(z["tree"]))
    version = _version(tree)
    if version > len(steps):
        raise LifeError(f"жизнь прошла {version} шагов переноса, а код знает {len(steps)}: код старее жизни")
    for step in steps[version:]:
        tree, arrays = step(tree, arrays)
    return decode(tree, arrays)


def _version(tree):
    if not (isinstance(tree, dict) and "$d" in tree):
        return 0
    return next((v for k, v in tree["$d"] if k == "version"), 0)


def fit(old, fresh, where="мозг", said=None):
    """Прожитую часть old — к форме свежего образца fresh из нового кода (см. докстроку модуля).
    said — список, куда пишется, что расширено и что добавлено. Отдаёт часть новой формы."""
    said = [] if said is None else said
    if isinstance(fresh, np.ndarray) and isinstance(old, np.ndarray):
        return _widen(old, fresh, where, said)
    if isinstance(fresh, dict) and isinstance(old, dict):  # параметры словарём (как у _MLP)
        for k, v in fresh.items():
            if k not in old:
                old[k] = v
                said.append(f"{where}[{k}]: новое — с нуля")
            elif v is not None:
                old[k] = fit(old[k], v, f"{where}[{k}]", said)
        return old
    if isinstance(fresh, type) or not (hasattr(fresh, "__dict__") and hasattr(old, "__dict__")):
        return old
    if type(old) is not type(fresh):
        raise LifeError(
            f"{where}: был {_name(type(old))}, а код ждёт {_name(type(fresh))} — нужен шаг переноса"
        )
    inputs = {}  # входы, которые выросли: старый размер первой оси → новый
    for k, v in vars(fresh).items():
        if k not in vars(old):
            setattr(old, k, v)
            said.append(f"{where}.{k}: новое — с нуля")
        elif v is not None:
            was = getattr(old, k)
            setattr(old, k, fit(was, v, f"{where}.{k}", said))
            if isinstance(was, np.ndarray) and was.ndim and was.shape[0] != getattr(old, k).shape[0]:
                inputs[was.shape[0]] = getattr(old, k).shape[0]
    for k, v in vars(old).items():  # память о прожитом (списки, словари входов) — к новым входам, нули
        if isinstance(v, list | tuple | dict) and inputs:
            setattr(old, k, _pad(v, inputs))
    return old


def _pad(x, inputs):
    if isinstance(x, dict):
        return {k: _pad(v, inputs) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return type(x)(_pad(v, inputs) for v in x)
    if isinstance(x, np.ndarray) and x.ndim and x.shape[-1] in inputs:
        return np.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, inputs[x.shape[-1]] - x.shape[-1])])
    return x


def _widen(old, fresh, where, said):
    if old.shape == fresh.shape:
        return old
    if old.ndim != fresh.ndim or any(0 < f < o for o, f in zip(old.shape, fresh.shape, strict=True)):
        raise LifeError(f"{where}: форма {old.shape} → {fresh.shape} — не рост, нужен шаг переноса")
    shape = tuple(o if f == 0 else f for o, f in zip(old.shape, fresh.shape, strict=True))
    if shape == old.shape:
        return old  # выросла только память
    new = np.zeros(shape, old.dtype)
    new[tuple(slice(0, o) for o in old.shape)] = old
    said.append(f"{where}: {old.shape} → {shape} (Net2Net, новые молчат)")
    return new


class Life:
    """Жизнь: части мозга по именам (`parent`, `consciousness/words`…), сид рождения и прожитые дни."""

    def __init__(self, root, seed, parts=None, days=None):
        self.dir, self.seed = Path(root) / LIFE, seed
        self.parts, self.days = parts or {}, days or []
        self.lock = threading.RLock()  # части меняют потоки сессии и голоса; запись — целиком (не в файл)
        self.session, self.clock, self.saved = None, 0.0, None  # сессия, что идёт сейчас, и её время, с
        self.flushed = 0  # сколько кадров дня для снов уже дописано в DAY
        self.readonly = False  # 2D-сессия (--flat): жизнь только читается, в файл не пишется (Г5, ZEP-139)
        self.checkup = None  # УЗИ живого после ночи (runs/live/checkup.py, ZEP-142): life → итог; None — нет

    @classmethod
    def open(cls, root, seed):
        """Продолжить жизнь из root/life (последняя целая копия) или начать новую (ещё не родился)."""
        folder = Path(root) / LIFE
        days = sorted((folder / DAYS).glob("day-*.npz"), key=lambda p: -int(p.stem.split("-")[1]))
        tried = []
        for path in [folder / FILE, *(folder / f"life.{i}.npz" for i in range(1, KEEP + 1)), *days]:
            if not path.exists():
                continue
            tried.append(path.name)
            try:
                state = read(path)
            except (OSError, ValueError, KeyError, LifeError) as e:
                print(f"{path.name} не читается ({e}) — беру прошлую копию", flush=True)
                continue
            if seed is not None and state["seed"] != seed:  # None — открыть любую (отчёт)
                raise LifeError(f"жизнь в {folder} — сида {state['seed']}, а запуск просит {seed}")
            life = cls(root, state["seed"], state["parts"], state["days"])
            life._unflush()
            return life
        if tried:  # жизнь есть, но ни одна копия не читается — не рожать нового молча
            raise LifeError(f"ни одна копия жизни в {folder} не читается: {', '.join(tried)}")
        return cls(root, seed)

    @property
    def born(self):
        return bool(self.parts)

    @property
    def age(self):
        """Прожитые дни: сессии от MIN_DAY минут (Г3 питча целостности)."""
        return sum(d["minutes"] >= MIN_DAY for d in self.days)

    def _home(self, name):
        """Где живёт часть name: «голова/навык» — в навыках головы (ZEP-140), иначе — в самой жизни."""
        head, _, skill = name.partition("/")
        if not skill:
            return self.parts, head
        if head not in self.parts:
            raise LifeError(f"навык {name}: головы {head} ещё нет — сначала рождение (birth)")
        return self.parts[head].skills, skill

    def get(self, name):
        """Часть мозга по имени («parent», «consciousness», «subconscious/sleep»…) или None."""
        head, _, skill = name.partition("/")
        if not skill:
            return self.parts.get(head)
        return self.parts[head].skills.get(skill) if head in self.parts else None

    def grow(self, name, make, fresh=None):
        """Часть мозга name: прожитая, а если её ещё нет — вырастить make() (учится с нуля только она).
        fresh() — дешёвый свежий образец из нового кода: прожитая часть переносится к его форме (fit).
        Навык («голова/навык») живёт внутри своей головы (ZEP-140)."""
        home, key = self._home(name)
        if key not in home:
            home[key] = make()
        elif fresh is not None:
            said = []
            home[key] = fit(home[key], fresh(), name, said)
            for line in said:
                print(f"перенос: {line}", flush=True)
        return home[key]

    def lived(self, session, minutes):
        """Записать в журнал прожитую сессию."""
        self.days.append({"day": len(self.days) + 1, "session": str(session), "minutes": float(minutes)})

    def night(self, steps=NIGHT_STEPS, log=True):
        """Ночь после сессии (ZEP-120, Г1 питча): подсознание учит образ дня (сны комнаты) и отпускает
        кадры, связка слов проигрывает пары дня (Г4); тяга не держит объятие. Пишется в журнал дня."""
        dreamer = self.get("subconscious/dreamer")
        frames = len(dreamer.day) if dreamer is not None else 0
        if frames > 1:
            dreamer.grow()  # образ всей жизни дообучается (ZEP-139); кадры дня — в нём, сами не хранятся
        words = self.get("consciousness/words")
        if words is not None:
            words.replay(steps)
        sub = self.parts.get("subconscious")
        if hasattr(sub, "sleep"):  # пачка дня подсознания из такта голов (ZEP-141) — учится ночью
            sub.sleep()
        if log and self.days:  # дневной сон посреди сессии (ZEP-134) — не ночь прошлого дня
            self.days[-1]["night"] = {"frames": frames, "replay": steps if words is not None else 0}

    def begin(self, session):
        """Сессия началась: её день запишется, даже если запуск прервут (close_day)."""
        self.session, self.clock = str(session), 0.0

    def close_day(self):
        """Сессия кончилась (как угодно: время вышло, Ctrl+C, закрыли окно): день в журнал, ночь, запись.
        Второй вызов ничего не делает."""
        with self.lock:
            if self.session is None:
                return
            self.lived(self.session, self.clock / 60)
            self.session = None
            self.night()
            if self.checkup is not None and self.days[-1]["minutes"] >= MIN_DAY:  # пробный запуск не меряем
                print("УЗИ живого после ночи (несколько минут)…", flush=True)
                self.days[-1]["checkup"] = self.checkup(self)
            if self.save():
                self._keep_day()

    def save(self):
        """Сохранить; прошлые KEEP копий сдвигаются (life.1 — самая свежая). Мозг с nan или
        несохраняемый — запись отказывает (тревога), на диске остаётся прошлая целая жизнь. Отдаёт,
        записано ли."""
        if self.readonly:
            return False
        with self.lock:
            try:
                self._save()
            except LifeError as e:
                log.error("жизнь не записана: %s", e)
                return False
        self.saved = time.strftime("%H:%M:%S")
        return True

    def _save(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        dreamer = self.get("subconscious/dreamer")
        frames = dreamer.day if dreamer is not None else []
        if dreamer is not None:
            dreamer.day = []  # кадры дня — в DAY, не в файл жизни
        try:
            packed = _pack({"version": len(STEPS), "seed": self.seed, "parts": self.parts, "days": self.days})
        finally:
            if dreamer is not None:
                dreamer.day = frames
        self._flush(frames)
        for i in range(KEEP - 1, 0, -1):
            older = self.dir / f"life.{i}.npz"
            if older.exists():
                older.replace(self.dir / f"life.{i + 1}.npz")
        if (self.dir / FILE).exists():
            (self.dir / FILE).replace(self.dir / "life.1.npz")
        _put(self.dir / FILE, packed)

    def _flush(self, frames):
        """Новые кадры дня — дописать в DAY (numpy tofile); ночь их забрала — файла дня нет."""
        path = self.dir / DAY
        if not frames or self.flushed > len(frames):
            path.unlink(missing_ok=True)
            self.flushed = 0
        if frames:
            with path.open("ab") as f:
                np.asarray(frames[self.flushed :], np.float32).tofile(f)
            self.flushed = len(frames)

    def _unflush(self):
        """Открыли жизнь посреди дня (сбой до ночи): кадры дня — из DAY обратно в образ дня."""
        dreamer, path = self.get("subconscious/dreamer"), self.dir / DAY
        if dreamer is None or dreamer.shape is None or not path.exists():
            return
        frames = np.fromfile(path, np.float32).reshape(-1, int(np.prod(dreamer.shape)))
        dreamer.day = list(frames)
        self.flushed = len(frames)

    def _keep_day(self):
        """Копия на конец дня (ротация «дед — отец — сын»): KEEP последних дней, отдельно от копий слов."""
        folder = self.dir / DAYS
        folder.mkdir(exist_ok=True)
        shutil.copy2(self.dir / FILE, folder / f"day-{len(self.days)}.npz")
        for old in sorted(folder.glob("day-*.npz"), key=lambda p: int(p.stem.split("-")[1]))[:-KEEP]:
            old.unlink()


def birth(life, seed):
    """Родиться (один раз за жизнь): мозг сида при рождении из кэша runs.brains, метакогниция на
    отложенной утробе и почки подсознания и сознания (как в вехе 1.5), зрение после дня мира (2.3)."""
    parent = life.grow("parent", lambda: brain(seed), fresh=lambda: Parent(seed))
    if "metacognition" not in life.parts:
        fit, _ = heldout_womb(seed)
        nest = bud(Nest(parent, ConfidenceHead().fit(parent, fit)), parent, seed=seed)
        life.parts["metacognition"] = nest.meta
        life.parts["subconscious"] = nest.places["subconscious"]
        life.parts["consciousness"] = nest.places["consciousness"]
    if life.get("consciousness/vision") is None:  # зрение дозревает на дне той комнаты, где он живёт
        day, vision, scene = room_sight(seed)
        life.grow("subconscious/dreamer", lambda: day)  # этот же день — первый образ его снов
        life.grow("consciousness/vision", lambda: vision)
        life.grow("consciousness/scene", lambda: scene)
    life.grow("subconscious/longing", Longing, fresh=Longing)
    life.grow("subconscious/dreamer", Dreamer, fresh=Dreamer)
    life.grow("subconscious/sleep", Sleep, fresh=Sleep)
    return life


def room_sight(seed, **room):
    """Зрение, дозревшее на дне 3D-комнаты (как при рождении жизни; веха 2.2 в 3D, ZEP-142):
    (день комнаты — образ снов, зрение, масштаб сцены); room — как у room3d.Room."""
    day = room_day(seed, **room)
    frames = np.asarray(day.day).reshape(-1, *day.shape).mean((1, 4)).astype(np.float32)
    vision = Vision(seed).learn(frames)
    return day, vision, Scene(vision.see(frames))


class Scene:
    """Признак сцены для связки слов (ZEP-125): признаки зрения в масштабе дня рождения и единичной
    длины. Без этого SFA на новых кадрах даёт числа в тысячи, и связка слов «взрывается» (nan)."""

    def __init__(self, day):
        self.mu, self.sd = day.mean(0), day.std(0) + 1e-6

    def __call__(self, x):
        z = (np.asarray(x, float) - self.mu) / self.sd
        return z / (np.linalg.norm(z, axis=-1, keepdims=True) + 1e-9)


def seeing(life):
    """Зрение жизни для живого режима: кадры (T, 64, 64) → признаки сцены (T, SLOW) единичной длины."""
    vision, scene = life.get("consciousness/vision"), life.get("consciousness/scene")
    return lambda frames: scene(vision.see(frames))
