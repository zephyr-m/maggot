"""saltic_coder (ZEP-151): сбор данных, разбор ответов модели, ноутбук Kaggle.

Сам компилятор Saltic здесь не нужен: эталоны и кривой код бенч проверяет в job saltic
(python -m saltic_coder.bench --self-test).
"""

import json

from saltic_coder import bench, collect, launch

FILE = """-- wallet — кошелёк: копит сумму.

use io

Wallet = Box {
    total = 1

    skill pay(price) {
        total = total + price
        out total
    }

    skill empty() {
        out total == 0
    }
}
"""


def test_header_is_the_task():
    header, code = collect.split_header(FILE)
    assert header == "wallet — кошелёк: копит сумму."
    assert code.startswith("use io")


def test_skills_found_with_bodies():
    names = [name for name, _, _ in collect.find_skills(FILE)]
    assert names == ["pay", "empty"]


def test_skill_example_has_hole_and_answer():
    name, start, end = collect.find_skills(FILE)[0]
    ex = collect.skill_example("x/wallet.saltic", FILE, name, start, end, 10000)
    asked, answer = (m["content"] for m in ex["messages"])
    assert "<ДОПИШИ>" in asked
    assert "total = total + price" not in asked
    assert "total = total + price" in answer


def test_broken_code_never_reaches_dataset(tmp_path, monkeypatch):
    repo = tmp_path / "saltic"
    for rel in ("soul/ok/wallet.saltic", "soul/checks/errors/bad.saltic", "tests/fixtures/bad.saltic"):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(FILE.replace("wallet", rel.split("/")[-2]), encoding="utf-8")
    out = tmp_path / "data"
    monkeypatch.setattr("sys.argv", ["collect", "--repos", str(repo), "--out", str(out), "--eval-share", "0"])
    collect.main()
    paths = {
        json.loads(line)["path"] for line in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()
    }
    assert paths == {"saltic/soul/ok/wallet.saltic"}


def test_code_taken_from_fence():
    assert bench.extract_code("вот:\n```saltic\nuse io\n```\nвсё") == "use io\n"
    assert bench.extract_code("use io") == "use io\n"


def test_pass_at_k():
    assert bench.pass_at_k(4, 0, 1) == 0.0
    assert bench.pass_at_k(4, 4, 1) == 1.0
    assert bench.pass_at_k(4, 1, 4) == 1.0
    assert abs(bench.pass_at_k(4, 1, 1) - 0.25) < 1e-9


def test_every_task_has_reference():
    for t in bench.load_tasks():
        assert (bench.HERE.parent / t["solution"]).is_file(), t["id"]


def test_kernel_carries_ref_and_gpu(tmp_path):
    kid = launch.kernel("claude/x", tmp_path, "--epochs 2")
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text(encoding="utf-8"))
    code = (tmp_path / "kaggle_train.py").read_text(encoding="utf-8")
    assert kid == "zephyrmuldash/saltic-coder"
    assert meta["enable_gpu"] and meta["enable_internet"]
    assert "REF = 'claude/x'" in code
    assert "TRAIN_ARGS = '--epochs 2'" in code
