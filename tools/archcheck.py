"""Архитектурные правила (Saltic) поверх import-linter: python tools/archcheck.py

  1. Модуль (файл .py) не длиннее MAX_LINES строк.
  2. У узла не больше MAX_CHILDREN детей: у пакета — модулей и подпакетов,
     у корня — пакетов.
  3. У каждого пакета есть паспорт PASSPORT.toml: роль и от каких пакетов он зависит.
     Паспорт сверяется с кодом: каждый импорт другого пакета заявлен, каждая заявка
     используется. Заявка в depends_on должна идти вниз по слоям из .importlinter;
     импорт вверх по слоям пишется только в [debt] со ссылкой на задачу (ZEP-NN).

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


def main(root=ROOT):
    cfg = load_config(root)
    errs = check_lines(root, cfg) + check_children(root, cfg) + check_passports(root, cfg, load_layers(root))
    for e in errs:
        print("✗", e)
    print(f"archcheck: {'нарушений нет' if not errs else f'{len(errs)} нарушений'}")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
