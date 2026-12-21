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
    monkeypatch.setattr(
        "sys.argv",
        ["collect", "--repos", str(repo), "--out", str(out), "--eval-share", "0", "--programs-repeat", "0"],
    )
    collect.main()
    paths = {
        json.loads(line)["path"] for line in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()
    }
    assert paths == {"saltic/soul/ok/wallet.saltic"}


def test_code_taken_from_fence():
    assert bench.extract_code("вот:\n```saltic\nuse io\n```\nвсё") == "use io\n"
    assert bench.extract_code("use io") == "use io\n"
    # ответ оборвался по длине, закрывающих кавычек нет — компилятор не должен видеть ```
    assert bench.extract_code("```saltic\nuse io\nuse io") == "use io\nuse io\n"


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


def test_progress_posts_once_then_edits_and_throttles(monkeypatch):
    # Given прогон в Actions, When Kaggle опрашивается каждую минуту, Then одна задача, один комментарий,
    # правка не чаще EVERY; без токена — тишина.
    calls = []

    def api(_self, method, path, body):
        calls.append((method, path))
        return {"number": 9} if path == "issues" else {"id": 77}

    monkeypatch.setattr(launch.Progress, "_api", api)
    env = {"GITHUB_TOKEN": "t", "GITHUB_REPOSITORY": "zephyr-m/maggot", "GITHUB_RUN_ID": "1"}
    p = launch.Progress("ход", env)
    p("running", "шаг 1")
    p("running", "шаг 2")  # раньше EVERY — молчит
    p("complete", "конец", force=True)
    p.close(ok=True)
    assert calls == [
        ("POST", "issues"),
        ("POST", "issues/9/comments"),
        ("PATCH", "issues/comments/77"),
        ("PATCH", "issues/9"),
    ]
    silent = launch.Progress("ход", {})
    silent("running", "лог")
    silent.close(ok=True)
    assert len(calls) == 4


def test_live_log_reopens_while_running(tmp_path, monkeypatch):
    # Given поток --follow закрылся (ноутбук был в очереди), When опрос и прогон ещё идёт, Then поток открыт заново;
    # прогон закончился — заново не открываем.
    opened = []

    class Proc:
        def poll(self):
            return 0

    monkeypatch.setattr(launch.subprocess, "Popen", lambda *a, **k: opened.append(a[0]) or Proc())
    p = launch.Progress("ход", {})
    p.follow("zephyrmuldash/saltic-coder", tmp_path / "live.log")
    p("kernelworkerstatus.running", "")
    p("kernelworkerstatus.complete", "")
    assert len(opened) == 2
    assert opened[0][-1] == "--follow"


def test_attach_watches_without_push(tmp_path, monkeypatch):
    # Given обучение уже идёт на Kaggle, When launch --attach 2, Then новая версия не пушится, а следим именно
    # за версией 2: без номера Kaggle берёт последнюю, а это может быть отменённая.
    calls = []
    monkeypatch.setattr(launch.kaggle_run, "_kaggle", lambda *a: calls.append(a) or "")
    monkeypatch.setattr(launch.kaggle_run, "_wait", lambda *_a, **_k: "kernelworkerstatus.complete")
    monkeypatch.setattr(launch.Progress, "follow", lambda *_a: None)
    monkeypatch.setattr(launch.subprocess, "run", lambda *_a, **_k: type("R", (), {"stdout": ""})())
    monkeypatch.setattr(launch, "summary", lambda _out: {"after": {"solved": 1}})
    launch.main(["--attach", "2", "--out", str(tmp_path)])
    assert not [c for c in calls if c[:2] == ("kernels", "push")]
    assert ("kernels", "output", "zephyrmuldash/saltic-coder/2") in [c[:3] for c in calls]


def test_live_log_mojibake_is_undone():
    # Given поток Kaggle прочитал UTF-8 как latin-1, When хвост идёт в задачу, Then русский текст читается.
    assert launch.unmangle("шаг 80/557 · осталось".encode().decode("latin-1")) == "шаг 80/557 · осталось"
    assert launch.unmangle("уже нормальный текст") == "уже нормальный текст"
    # управляющие байты Kaggle печатает «шапкой»: так «шаг» и пришёл в задачу на самом деле
    assert launch.unmangle("Ñ^HÐ°Ð³ 90/557 Â· Ð¾Ñ^AÑ^BÐ°Ð»Ð¾Ñ^AÑ^L") == "шаг 90/557 · осталось"
    assert launch.unmangle("x ^H y") == "x ^H y"


def test_programs_do_not_overlap_bench():
    # Given учебные программы (ZEP-152), When их сверяют с бенчем, Then ни задачи, ни решения бенча
    # в них нет: иначе бенч «после» мерил бы зубрёжку, а не умение.
    tasks, programs = bench.load_tasks(), bench.load_tasks(bench.PROGRAMS)
    bench_code = {(bench.HERE.parent / t["solution"]).read_text(encoding="utf-8").strip() for t in tasks}
    assert len(programs) >= 200
    assert len({p["id"] for p in programs}) == len(programs)
    assert not {p["id"] for p in programs} & {t["id"] for t in tasks}
    assert not {p["prompt"] for p in programs} & {t["prompt"] for t in tasks}
    for p in programs:
        code = (bench.HERE.parent / p["solution"]).read_text(encoding="utf-8")
        assert code.strip() not in bench_code, p["id"]
        assert "io.show" in code, p["id"]  # вывод программой, а не out — то, чего модели не хватило


def test_program_example_is_bench_shaped():
    # Given учебная программа, When collect делает пример, Then вопрос — как в бенче, ответ — её код.
    ex = collect.program_examples(bench.PROGRAMS)
    first = bench.load_tasks(bench.PROGRAMS)[0]
    assert ex[0]["kind"] == "program"
    assert ex[0]["messages"][0]["content"] == bench.prompt(first)
    code = (bench.HERE.parent / first["solution"]).read_text(encoding="utf-8")
    assert ex[0]["messages"][1]["content"] == collect.fence(code)


def test_kernel_continues_from_lora(tmp_path):
    # Given доучивание, When собран ноутбук, Then набор данных с адаптером подключён, аргументы вписаны.
    launch.kernel("main", tmp_path, "--skip-bench-before", "--sample 400", launch.DATASET)
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text(encoding="utf-8"))
    code = (tmp_path / "kaggle_train.py").read_text(encoding="utf-8")
    assert meta["dataset_sources"] == ["zephyrmuldash/saltic-coder-lora"]
    assert "COLLECT_ARGS = '--sample 400'" in code
    assert "FROM_LORA = 'zephyrmuldash/saltic-coder-lora'" in code


def test_upload_lora_takes_only_adapter(tmp_path, monkeypatch):
    # Given вывод версии с адаптером, When адаптер выгружается, Then качается только lora/, набор
    # данных создаётся из его файлов и ждёт готовности Kaggle.
    calls = []

    def fake_kaggle(*args):
        calls.append(args)
        lora = tmp_path / "lora-upload" / "output" / "out" / "lora"
        lora.mkdir(parents=True)
        (lora / "adapter_config.json").write_text("{}", encoding="utf-8")
        return ""

    def fake_run(cmd, **_kw):
        calls.append(tuple(cmd))
        return launch.subprocess.CompletedProcess(cmd, 0, "ready", "")

    monkeypatch.setattr(launch.kaggle_run, "_kaggle", fake_kaggle)
    monkeypatch.setattr(launch.subprocess, "run", fake_run)
    assert launch.upload_lora("2", tmp_path / "lora-upload") == launch.DATASET
    assert calls[0][:2] == ("kernels", "output") and "zephyrmuldash/saltic-coder/2" in calls[0]
    assert calls[0][-2:] == ("--file-pattern", "lora/")
    data = tmp_path / "lora-upload" / "dataset"
    assert (data / "adapter_config.json").exists()
    assert json.loads((data / "dataset-metadata.json").read_text(encoding="utf-8"))["id"] == launch.DATASET
    assert any(c[:3] == ("kaggle", "datasets", "create") for c in calls)
