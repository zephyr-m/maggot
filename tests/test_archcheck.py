"""Архитектурные правила (tools/archcheck.py): сам репозиторий чист, а каждое правило ловит нарушение."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import archcheck  # noqa: E402


def _repo(tmp_path, passport_low="depends_on = []", passport_high='depends_on = ["low"]', n_mods=1, lines=3):
    (tmp_path / ".importlinter").write_text(
        "[importlinter:contract:layers]\nname = x\ntype = layers\nlayers =\n    high\n    low\n"
    )
    (tmp_path / "pyproject.toml").write_text(
        '[tool.archcheck]\nmax_lines = 10\nmax_children = 2\npackages = ["high", "low"]\n'
    )
    for pkg, pp in (("low", passport_low), ("high", passport_high)):
        (tmp_path / pkg).mkdir()
        (tmp_path / pkg / "__init__.py").write_text("")
        (tmp_path / pkg / "PASSPORT.toml").write_text(f'role = "r"\n{pp}\n')
    (tmp_path / "high" / "a.py").write_text("import low\n" + "x = 1\n" * lines)
    for i in range(n_mods):
        (tmp_path / "low" / f"m{i}.py").write_text("y = 1\n")
    return tmp_path


def _errs(root):
    cfg = archcheck.load_config(root)
    layers = archcheck.load_layers(root)
    return (
        archcheck.check_lines(root, cfg)
        + archcheck.check_children(root, cfg)
        + archcheck.check_passports(root, cfg, layers)
    )


def test_repo_is_clean():
    assert archcheck.main(ROOT) == 0


def test_clean_toy(tmp_path):
    assert _errs(_repo(tmp_path)) == []


def test_long_module(tmp_path):
    assert any("строк" in e for e in _errs(_repo(tmp_path, lines=20)))


def test_too_many_children(tmp_path):
    assert any("детей" in e for e in _errs(_repo(tmp_path, n_mods=3)))


def test_missing_passport(tmp_path):
    root = _repo(tmp_path)
    (root / "low" / "PASSPORT.toml").unlink()
    assert any("нет паспорта" in e for e in _errs(root))


def test_undeclared_import(tmp_path):
    assert any("молчит" in e for e in _errs(_repo(tmp_path, passport_high="depends_on = []")))


def test_stale_declaration(tmp_path):
    assert any("кода с этим" in e for e in _errs(_repo(tmp_path, passport_low='depends_on = ["high"]')))


def test_upward_dependency_must_be_debt(tmp_path):
    root = _repo(tmp_path, passport_low='depends_on = ["high"]')
    (root / "low" / "b.py").write_text("import high\n")
    errs = _errs(root)
    assert any("вверх по слоям" in e for e in errs)
    (tmp_path / "r2").mkdir()
    root2 = _repo(tmp_path / "r2", passport_low='[debt]\nhigh = "ZEP-1"')
    (root2 / "low" / "b.py").write_text("import high\n")
    assert _errs(root2) == []


def test_debt_needs_task(tmp_path):
    root = _repo(tmp_path, passport_low='[debt]\nhigh = "потом"')
    (root / "low" / "b.py").write_text("import high\n")
    assert any("без задачи" in e for e in _errs(root))
