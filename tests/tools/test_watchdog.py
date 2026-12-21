"""Сторож PR (tools/watchdog.py, ZEP-61): критерии приёмки Given/When/Then — по тесту на каждый."""

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import watchdog  # noqa: E402

NOW = datetime(2026, 12, 18, 13, 0, tzinfo=UTC)
REPO = "zephyr-m/maggot"


def _ago(minutes):
    return (NOW - timedelta(minutes=minutes)).isoformat().replace("+00:00", "Z")


def _pr(state="clean", draft=False, auto_merge=None, labels=(), sha="abc1234", fork=False):
    return {
        "number": 7,
        "draft": draft,
        "mergeable_state": state,
        "auto_merge": auto_merge,
        "labels": [{"name": n} for n in labels],
        "head": {"sha": sha, "ref": "feature", "repo": {"full_name": "someone/fork" if fork else REPO}},
    }


def _check(status="completed", conclusion="success", started=10, completed=5):
    return {
        "status": status,
        "conclusion": conclusion if status == "completed" else None,
        "started_at": _ago(started),
        "completed_at": _ago(completed) if status == "completed" else None,
    }


def _plan(pr=None, check=None, head_age=60):
    return watchdog.diagnose(pr or _pr(), check, NOW - timedelta(minutes=head_age), NOW)


# ---------- решения (diagnose) ----------


def test_conflict_is_stuck_at_once():
    # Given PR в конфликте с main, When сторож проходит, Then метки conflict и stuck.
    plan = _plan(_pr(state="dirty"), _check())
    assert plan.conflict
    assert plan.stuck == "conflict"


def test_missing_ci_is_kicked_after_5_minutes():
    # Given проверки pytest на голове нет дольше 5 мин, Then сторож запускает tests, но ещё не кричит.
    assert _plan(check=None, head_age=3) == watchdog.Plan()
    plan = _plan(check=None, head_age=6)
    assert plan.kick
    assert plan.stuck is None


def test_cancelled_ci_is_kicked():
    # Given pytest на голове отменён, Then сторож запускает tests заново.
    assert _plan(check=_check(conclusion="cancelled"), head_age=10).kick


def test_skipped_pytest_counts_as_green():
    # Given PR только в saltic_coder: pytest пропущен фильтром путей (ZEP-151), Then CI не перезапускается.
    plan = _plan(check=_check(conclusion="skipped"))
    assert not plan.kick
    assert plan.stuck is None


def test_missing_ci_for_30_minutes_is_stuck():
    # Given проверки pytest нет 30+ мин, Then stuck «CI не стартовал» (и ещё один запуск).
    plan = _plan(check=None, head_age=31)
    assert plan.stuck == "no_ci"
    assert plan.kick


def test_hung_run_is_cancelled_and_restarted():
    # Given pytest в очереди или идёт 45+ мин, Then прогон отменён и запущен заново.
    assert _plan(check=_check(status="queued", started=46)) == watchdog.Plan(cancel_hung=True, kick=True)
    assert _plan(check=_check(status="in_progress", started=10)) == watchdog.Plan()


def test_red_ci_for_30_minutes_is_stuck():
    # Given pytest красный 30+ мин без нового коммита, Then stuck «CI красный»; раньше — тишина (агенту уже пришло событие CI).
    assert _plan(check=_check(conclusion="failure", completed=31)).stuck == "red"
    assert _plan(check=_check(conclusion="failure", completed=10)).stuck is None


def test_green_unmerged_pr_is_stuck():
    # Given pytest зелёный, конфликта нет, PR не смёржен 30+ мин, Then stuck: автомерж выключен / не сработал.
    assert _plan(_pr(), _check(completed=31)).stuck == "no_automerge"
    assert _plan(_pr(state="blocked", auto_merge={"merge_method": "squash"}), _check(completed=31)).stuck == (
        "automerge_stuck"
    )
    assert _plan(_pr(), _check(completed=10)) == watchdog.Plan()


def test_behind_branch_is_updated():
    # Given ветка отстала и main требует свежести, Then ветка обновлена и tests запущен.
    assert _plan(_pr(state="behind"), _check()) == watchdog.Plan(update_branch=True, kick=True)


def test_drafts_and_unknown_are_left_alone():
    # Черновики не трогаем; mergeable ещё не посчитан — ждём следующего обхода, метки не меняем.
    assert _plan(_pr(state="dirty", draft=True)) == watchdog.Plan()
    assert _plan(_pr(state="unknown")) is None


def test_superseded_and_closed_runs_are_cancelled():
    # Given прогон PR-события на коммите, который уже не голова открытого PR, Then он отменяется.
    runs = [
        {"id": 1, "event": "pull_request", "status": "in_progress", "head_sha": "old"},
        {"id": 2, "event": "pull_request", "status": "in_progress", "head_sha": "head"},
        {"id": 3, "event": "push", "status": "in_progress", "head_sha": "main"},
        {"id": 4, "event": "pull_request", "status": "completed", "head_sha": "old"},
        {"id": 5, "event": "pull_request", "status": "in_progress", "head_sha": "old", "name": "kaggle"},
    ]
    assert watchdog.stale_runs(runs, {"head"}) == [1]  # прогон на Kaggle ждёт и после мержа (ZEP-108)


# ---------- действия (Watchdog на подставном GitHub) ----------


class FakeGitHub:
    def __init__(self, pr, check=None, head_age=60, comments=(), runs=(), unknown=0):
        self.unknown = unknown  # столько первых GET pulls/{n} отвечают mergeable_state=unknown
        self.pr, self.check, self.comments, self.runs = pr, check, list(comments), list(runs)
        self.head_time, self.writes = _ago(head_age), []

    def api(self, method, path, body=None):
        if method != "GET":
            self.writes.append((method, path, body))
            return None
        if path.startswith("/pulls?"):
            return [self.pr]
        if path.startswith("/pulls/"):
            self.unknown -= 1
            return {**self.pr, "mergeable_state": "unknown"} if self.unknown >= 0 else self.pr
        if "/check-runs" in path:
            return {"check_runs": [self.check] if self.check else []}
        if path.startswith("/commits/"):
            return {"commit": {"committer": {"date": self.head_time}}}
        if "/comments" in path:
            return [{"body": b} for b in self.comments]
        if path.startswith("/actions/runs?status=in_progress"):
            return {"workflow_runs": self.runs}
        return {"workflow_runs": []}


def _tend(gh):
    dog = watchdog.Watchdog(gh, REPO, NOW, pause=lambda _s: None)
    assert dog.run() == 0
    return gh.writes


def test_stuck_pr_gets_label_and_one_comment():
    # Given конфликт, When сторож проходит дважды, Then метки и ровно один комментарий на коммит и причину.
    gh = FakeGitHub(_pr(state="dirty"))
    writes = _tend(gh)
    assert ("POST", "/issues/7/labels", {"labels": ["conflict"]}) in writes
    assert ("POST", "/issues/7/labels", {"labels": ["stuck"]}) in writes
    comment = next(b["body"] for m, p, b in writes if p == "/issues/7/comments")
    assert watchdog.marker("conflict", "abc1234") in comment
    again = FakeGitHub(_pr(state="dirty", labels=("conflict", "stuck")), comments=[comment])
    assert _tend(again) == []


def test_unknown_mergeable_is_recounted():
    # Given сразу после мержа в main GitHub ещё не посчитал mergeable, When сторож проходит,
    # Then он ждёт пересчёта и всё равно видит конфликт; если так и не посчитан — метки не трогает.
    assert ("POST", "/issues/7/labels", {"labels": ["conflict"]}) in _tend(
        FakeGitHub(_pr(state="dirty"), unknown=2)
    )
    assert _tend(FakeGitHub(_pr(state="dirty", labels=("stuck",)), unknown=9)) == []


def test_kick_dispatches_tests_without_heavy():
    # Given CI не стартовал, Then workflow_dispatch tests на ветке PR без heavy; форк не трогаем.
    writes = _tend(FakeGitHub(_pr(), check=None, head_age=10))
    assert (
        "POST",
        "/actions/workflows/tests.yml/dispatches",
        {"ref": "feature", "inputs": {"heavy": "false"}},
    ) in writes
    assert _tend(FakeGitHub(_pr(fork=True), check=None, head_age=10)) == []


def test_resolved_pr_loses_stuck_label():
    # Given причина ушла (конфликт снят, CI идёт), Then метки stuck и conflict сняты, комментариев нет.
    writes = _tend(
        FakeGitHub(_pr(labels=("stuck", "conflict")), check=_check(status="in_progress", started=2))
    )
    assert sorted(writes) == [
        ("DELETE", "/issues/7/labels/conflict", None),
        ("DELETE", "/issues/7/labels/stuck", None),
    ]


def test_hung_run_cancel_and_sweep():
    # Given pytest висит 45+ мин, Then прогоны на голове отменены и tests запущен; устаревший прогон тоже отменён.
    runs = [{"id": 9, "event": "pull_request", "status": "in_progress", "head_sha": "abc1234"}]
    runs.append({"id": 8, "event": "pull_request", "status": "in_progress", "head_sha": "gone"})
    writes = _tend(FakeGitHub(_pr(), check=_check(status="in_progress", started=50), runs=runs))
    assert ("POST", "/actions/runs/9/force-cancel", None) in writes
    assert ("POST", "/actions/runs/8/force-cancel", None) in writes
    assert any(p.endswith("/dispatches") for _, p, _ in writes)


def test_merge_queue_runs_pytest():
    # Given очередь мержа включена, When PR встаёт в очередь, Then tests (и pytest в нём) идёт на merge_group.
    text = (ROOT / ".github/workflows/tests.yml").read_text()
    assert "\n  merge_group:" in text
    pytest_job = text.split("\n  pytest:")[1].split("\n  saltic:")[0]
    # условие у pytest — только фильтр путей PR (ZEP-151): merge_group и остальные события идут всегда
    assert "if:" not in pytest_job or "github.event_name != 'pull_request' ||" in pytest_job


def test_saltic_coder_only_pr_waits_for_lint():
    # Given PR только в saltic_coder (pytest пропущен фильтром, ZEP-151), Then обязательная проверка «pytest»
    # всё равно есть — заглушка ждёт lint и saltic и красная, если красные они.
    text = (ROOT / ".github/workflows/tests.yml").read_text()
    gate = text.split("\n  pytest-gate:")[1].split("\n  heavy:")[0]
    assert "name: pytest" in gate
    assert "needs: [changes, lint, saltic]" in gate
    assert "needs.changes.outputs.brain != 'true'" in gate
