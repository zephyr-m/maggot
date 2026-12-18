"""Архитектурные правила (Saltic) поверх import-linter: python tools/archcheck.py

  1. Модуль (файл .py) не длиннее MAX_LINES строк.
  2. У узла не больше MAX_CHILDREN детей: у пакета — модулей и подпакетов,
     у корня — пакетов.
  3. У каждого пакета есть паспорт PASSPORT.toml: роль и от каких пакетов он зависит.
     Паспорт сверяется с кодом: каждый импорт другого пакета заявлен, каждая заявка
     используется. Заявка в depends_on должна идти вниз по слоям из .importlinter;
     импорт вверх по слоям пишется только в [debt] со ссылкой на задачу (ZEP-NN).
  4. Карта модулей в спеке ([tool.archcheck.map]): у каждого пакета и подпакета есть
     строка; слой и «зависит от» совпадают с кодом; названы тесты, которые его
     проверяют (файлы есть); узел достижим импортами из точки входа прогонов, а
     если нет — в строке задача ZEP-NN, которая его подключит.

Настройки и исключения — в pyproject.toml, [tool.archcheck]. Исключение живёт только
с задачей; если нарушения уже нет, а исключение осталось, это тоже ошибка (хвост).
"""

import ast
import configparser
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TASK = re.compile(r"^ZEP-\d+$")


def load_config(root):
    return tomllib.loads((root / "pyproject.toml").read_text())["tool"]["archcheck"]


def load_layers(root):
    """Слои из .importlinter, сверху вниз."""
    ini = configparser.ConfigParser()
    ini.read(root / ".importlinter")
    return ini["importlinter:contract:layers"]["layers"].split()


def imported_packages(pkg_dir, packages):
    """Пакеты проекта, которые импортирует код пакета (кроме него самого)."""
    found = set()
    for f in pkg_dir.rglob("*.py"):
        for node in ast.walk(ast.parse(f.read_text(), str(f))):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            else:
                continue
            found |= {n.split(".")[0] for n in names}
    return (found & set(packages)) - {pkg_dir.name}


def children(node_dir):
    """Дети узла: модули .py (кроме __init__) и подпакеты."""
    mods = [p for p in node_dir.glob("*.py") if p.name != "__init__.py"]
    subs = [p for p in node_dir.iterdir() if p.is_dir() and any(p.glob("*.py"))]
    return len(mods) + len(subs)


def check_lines(root, cfg):
    errs, limit, allowed = [], cfg["max_lines"], cfg.get("lines_exceptions", {})
    seen = set()
    for top in cfg["packages"] + cfg.get("extra_nodes", []):
        for f in sorted((root / top).rglob("*.py")):
            rel = f.relative_to(root).as_posix()
            n = len(f.read_text().splitlines())
            if n > limit and rel not in allowed:
                errs.append(f"{rel}: {n} строк > {limit}")
            if rel in allowed:
                seen.add(rel)
                if n <= limit:
                    errs.append(f"{rel}: исключение {allowed[rel]} больше не нужно, убери его")
    errs += [f"{k}: исключение на файл, которого нет" for k in set(allowed) - seen]
    return errs


def check_children(root, cfg):
    errs, limit, allowed = [], cfg["max_children"], cfg.get("children_exceptions", {})
    nodes = {top: children(root / top) for top in cfg["packages"] + cfg.get("extra_nodes", [])}
    nodes["<корень>"] = len(cfg["packages"])
    for name, n in nodes.items():
        if n > limit and name not in allowed:
            errs.append(f"{name}: {n} детей > {limit}")
        if name in allowed and n <= limit:
            errs.append(f"{name}: исключение {allowed[name]} больше не нужно, убери его")
    errs += [f"{k}: исключение на узел, которого нет" for k in set(allowed) - set(nodes)]
    return errs


def check_passports(root, cfg, layers):
    errs, packages = [], cfg["packages"]
    rank = {p: i for i, p in enumerate(layers)}  # 0 — верхний слой
    for pkg in packages:
        path = root / pkg / "PASSPORT.toml"
        if not path.exists():
            errs.append(f"{pkg}: нет паспорта PASSPORT.toml")
            continue
        pp = tomllib.loads(path.read_text())
        if not str(pp.get("role", "")).strip():
            errs.append(f"{pkg}/PASSPORT.toml: пустая роль")
        deps, debt = set(pp.get("depends_on", [])), dict(pp.get("debt", {}))
        for d, task in debt.items():
            if not TASK.match(str(task)):
                errs.append(f"{pkg}/PASSPORT.toml: долг {d} без задачи ZEP-NN")
        real = imported_packages(root / pkg, packages)
        declared = deps | set(debt)
        errs += [f"{pkg}: импортирует {d}, а паспорт об этом молчит" for d in sorted(real - declared)]
        errs += [f"{pkg}: паспорт заявляет {d}, а кода с этим импортом нет" for d in sorted(declared - real)]
        for d in sorted(deps):
            if pkg in rank and d in rank and rank[d] < rank[pkg]:
                errs.append(f"{pkg}: depends_on {d} — это вверх по слоям; перенеси в [debt] с задачей")
        for d in sorted(debt):
            if pkg in rank and d in rank and rank[d] > rank[pkg]:
                errs.append(f"{pkg}: долг {d} идёт вниз по слоям — это не долг, перенеси в depends_on")
    return errs


def map_rows(root, cfg):
    """Строки таблицы карты: {узел: {колонка: текст}}."""
    m = cfg["map"]
    text = (root / m["file"]).read_text().split(m["heading"], 1)[1].split("\n## ", 1)[0]
    lines = [ln.strip().strip("|").split("|") for ln in text.splitlines() if ln.startswith("|")]
    head = [c.strip() for c in lines[0]]
    return {
        cells[0].strip().strip("`").rstrip("/"): dict(zip(head, (c.strip() for c in cells), strict=True))
        for cells in lines[2:]
    }


def module_file(root, name):
    base = root.joinpath(*name.split("."))
    for f in (base.with_suffix(".py"), base / "__init__.py"):
        if f.exists():
            return f
    return None


def reachable(root, entry):
    """Файлы проекта, достижимые импортами из модуля entry."""
    seen, todo = set(), [module_file(root, entry)]
    while todo:
        f = todo.pop()
        if f is None or f in seen:
            continue
        seen.add(f)
        for node in ast.walk(ast.parse(f.read_text(), str(f))):
            if isinstance(node, ast.Import):
                todo += [module_file(root, a.name) for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                todo.append(module_file(root, node.module))
                todo += [module_file(root, f"{node.module}.{a.name}") for a in node.names]
    return seen


def map_nodes(root, packages):
    """Пакеты и их подпакеты: путь узла → папка."""
    nodes = {}
    for pkg in packages:
        nodes[pkg] = root / pkg
        for init in (root / pkg).rglob("*/__init__.py"):
            nodes[init.parent.relative_to(root).as_posix()] = init.parent
    return nodes


def check_map(root, cfg, layers):
    if "map" not in cfg:
        return []
    packages, where = cfg["packages"], cfg["map"]["file"]
    rows, nodes = map_rows(root, cfg), map_nodes(root, packages)
    errs = [f"{where}: узла {n} нет в карте модулей" for n in sorted(set(nodes) - set(rows))]
    errs += [f"{where}: в карте узел {n}, которого нет в коде" for n in sorted(set(rows) - set(nodes))]
    live = reachable(root, cfg["map"]["entry"])
    for name in sorted(set(rows) & set(nodes)):
        row, top = rows[name], name.split("/")[0]
        layer = str(layers.index(top) + 1) if top in layers else "—"
        if row["Слой"] != layer:
            errs.append(f"{where}: {name} — слой {row['Слой']}, а в .importlinter {layer}")
        deps = sorted(d.strip("` ") for d in row["Зависит от"].split(",") if d.strip("`— "))
        real = sorted(imported_packages(nodes[name], packages))
        if deps != real:
            errs.append(f"{where}: {name} зависит от {real}, а в карте {deps}")
        tests = [t.strip("` ") for t in row["Проверяют"].split(",") if t.strip("`— ")]
        if not tests:
            errs.append(f"{where}: {name} — не названо ни одного теста")
        errs += [f"{where}: {name} — теста {t} нет" for t in tests if not (root / t).exists()]
        used = any(f.is_relative_to(nodes[name]) for f in live)
        task = re.search(r"ZEP-\d+", row["В прогонах"])
        if not used and not task:
            errs.append(f"{where}: {name} не подключён к прогонам и нет задачи ZEP-NN, которая подключит")
        if used and task:
            errs.append(f"{where}: {name} уже в прогонах, убери задачу {task.group()} из карты")
    return errs


def main(root=ROOT):
    cfg = load_config(root)
    layers = load_layers(root)
    errs = check_lines(root, cfg) + check_children(root, cfg) + check_passports(root, cfg, layers)
    errs += check_map(root, cfg, layers)
    for e in errs:
        print("✗", e)
    print(f"archcheck: {'нарушений нет' if not errs else f'{len(errs)} нарушений'}")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
