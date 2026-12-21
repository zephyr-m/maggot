"""Сторож PR (ZEP-61): ни один открытый PR не висит молча. python tools/watchdog.py

Запуск: workflow watchdog.yml — каждые 15 минут, после каждого мержа в main и вручную.
Обходит открытые PR (кроме черновиков) и по каждому решает (diagnose), затем делает (Watchdog.tend).

Чинит сам:
  - на голове PR нет обязательной проверки pytest (CI не стартовал, прогон отменён) — запускает
    tests на ветке PR через workflow_dispatch. Это единственный запуск, который GitHub не глушит
    для GITHUB_TOKEN (пуш и мерж от GITHUB_TOKEN новых прогонов не порождают), поэтому личный
    токен (PAT) сторожу не нужен;
  - прогон pytest висит в очереди или идёт дольше HUNG_AFTER — отменяет и запускает заново;
  - ветка отстала, а main требует свежести (mergeable_state = behind) — обновляет ветку и запускает tests;
  - прогоны PR-событий на коммите, который уже не голова открытого PR (новый пуш, PR закрыт), — отменяет.
Не может починить (конфликт, красный CI, зелёный PR не мержится) — метка stuck и один комментарий
на коммит и причину. Комментарий — событие PR: агент, подписанный на PR, просыпается; Zephyr
получает уведомление. Причина ушла — метка stuck снимается.
"""

import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

CHECK = "pytest"  # обязательная проверка main
WORKFLOW = "tests.yml"
KICK_AFTER = timedelta(minutes=5)  # столько ждём, пока GitHub сам запустит CI
STUCK_AFTER = timedelta(minutes=30)  # дальше — громко
HUNG_AFTER = timedelta(minutes=45)  # быстрый pytest идёт ~5 мин
STUCK, CONFLICT = "stuck", "conflict"
RECOUNT = (5, 10, 20)  # GitHub считает mergeable лениво: сразу после мержа в main у всех PR unknown
# force-cancel: обычный cancel не останавливает job с if: always() — прогон висел 40+ мин после cancel.
CANCEL = "force-cancel"
ACTIVE = ("queued", "in_progress", "waiting", "pending", "requested")

SAY = {
    "conflict": "⚠️ Конфликт с `main`: CI на этом PR не запустится, автомерж стоит. "
    "Влейте свежий main (`git fetch origin main && git merge origin/main`), разрешите конфликт и запушьте.",
    "no_ci": "⚠️ CI не стартовал 30+ мин: проверки `pytest` на голове PR нет или она отменена. "
    "Сторож перезапускал `tests` — не помогло. Смотрите Actions.",
    "red": "❌ `pytest` красный 30+ мин, нового коммита нет. Почините или закройте PR.",
    "no_automerge": "⏸ `pytest` зелёный, конфликта нет, но PR не смёржен 30+ мин: автомерж не включён. "
    "Включите автомерж или решите руками.",
    "automerge_stuck": "⏸ Автомерж включён, `pytest` зелёный, но PR не смёржен 30+ мин. "
    "Проверьте, что ещё блокирует мерж (обязательные проверки, ревью, очередь мержа).",
}


@dataclass
class Plan:
    kick: bool = False  # запустить tests на ветке PR
    cancel_hung: bool = False  # отменить висящие прогоны tests на голове PR
    update_branch: bool = False
    conflict: bool = False
    stuck: str | None = None  # причина из SAY


def when(stamp):
    return datetime.fromisoformat(stamp) if stamp else None


def diagnose(pr, check, head_time, now):
    """Что делать с PR. pr — из GET pulls/{n}; check — последний check run pytest на голове или None;
    head_time — время коммита-головы. None — GitHub ещё не посчитал mergeable, ждём следующего обхода."""
    state = pr["mergeable_state"]
    if pr["draft"] or state == "draft":
        return Plan()
    if state == "unknown":
        return None
    if state == "dirty":
        return Plan(conflict=True, stuck="conflict")
    if state == "behind":
        return Plan(update_branch=True, kick=True)
    age = now - head_time
    if check is None or check["conclusion"] in ("cancelled", "stale"):
        return Plan(kick=age >= KICK_AFTER, stuck="no_ci" if age >= STUCK_AFTER else None)
    if check["status"] != "completed":
        hung = now - (when(check["started_at"]) or head_time) >= HUNG_AFTER
        return Plan(cancel_hung=hung, kick=hung)
    waited = now - when(check["completed_at"]) >= STUCK_AFTER
    if check["conclusion"] not in ("success", "skipped"):  # skipped — PR не трогает мозг (ZEP-151)
        return Plan(stuck="red" if waited else None)
    if not waited:
        return Plan()
    return Plan(stuck="automerge_stuck" if pr["auto_merge"] else "no_automerge")


def stale_runs(runs, heads):
    """Прогоны PR-событий, которые ещё идут, хотя их коммит уже не голова открытого PR.

    Прогон на Kaggle (workflow kaggle, ZEP-108) не трогаем: он ждёт ноутбук часами и после мержа."""
    return [
        r["id"]
        for r in runs
        if r["event"] == "pull_request"
        and r["status"] in ACTIVE
        and r["head_sha"] not in heads
        and r.get("name") not in ("kaggle", "modal")
    ]


def marker(reason, sha):
    return f"<!-- watchdog:{reason}:{sha} -->"


class GitHub:
    """REST GitHub на GITHUB_TOKEN; только то, что нужно сторожу."""

    def __init__(self, repo, token):
        self.base, self.token = f"https://api.github.com/repos/{repo}", token

    def api(self, method, path, body=None):
        req = urllib.request.Request(
            self.base + path,
            method=method,
            data=None if body is None else json.dumps(body).encode(),
            headers={
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read()
        return json.loads(raw) if raw else None


class Watchdog:
    def __init__(self, gh, repo, now, pause=time.sleep):
        self.gh, self.repo, self.now, self.pause, self.log = gh, repo, now, pause, []

    def pull(self, number):
        """PR с посчитанным mergeable: первый GET запускает подсчёт, ждём и спрашиваем снова."""
        pr = self.gh.api("GET", f"/pulls/{number}")
        for wait in RECOUNT:
            if pr["mergeable_state"] != "unknown":
                break
            self.pause(wait)
            pr = self.gh.api("GET", f"/pulls/{number}")
        return pr

    def pytest_check(self, sha):
        runs = self.gh.api("GET", f"/commits/{sha}/check-runs?check_name={CHECK}&per_page=100")["check_runs"]
        return max(runs, key=lambda r: r["started_at"] or "", default=None)

    def tend(self, number):
        pr = self.pull(number)
        sha = pr["head"]["sha"]
        head_time = when(self.gh.api("GET", f"/commits/{sha}")["commit"]["committer"]["date"])
        plan = diagnose(pr, self.pytest_check(sha), head_time, self.now)
        if plan is None:
            self.log.append(f"#{number}: mergeable ещё не посчитан, следующий обход")
            return
        labels = {lb["name"] for lb in pr["labels"]}
        if plan.update_branch:
            self.gh.api("PUT", f"/pulls/{number}/update-branch", {"expected_head_sha": sha})
        if plan.cancel_hung:
            for run_id in self.active_runs(f"&head_sha={sha}"):
                self.gh.api("POST", f"/actions/runs/{run_id}/{CANCEL}")
        if plan.kick and pr["head"]["repo"]["full_name"] == self.repo:
            ref = pr["head"]["ref"]
            self.gh.api(
                "POST",
                f"/actions/workflows/{WORKFLOW}/dispatches",
                {"ref": ref, "inputs": {"heavy": "false"}},
            )
        self.label(number, labels, CONFLICT, plan.conflict)
        self.label(number, labels, STUCK, plan.stuck is not None)
        if plan.stuck:
            self.say(number, plan.stuck, sha)
        self.log.append(f"#{number}: {plan}")

    def label(self, number, labels, name, want):
        if want and name not in labels:
            self.gh.api("POST", f"/issues/{number}/labels", {"labels": [name]})
        if not want and name in labels:
            self.gh.api("DELETE", f"/issues/{number}/labels/{name}")

    def say(self, number, reason, sha):
        tag = marker(reason, sha)
        comments = self.gh.api("GET", f"/issues/{number}/comments?per_page=100")
        if not any(tag in c["body"] for c in comments):
            body = f"{SAY[reason]}\n\nСторож PR (ZEP-61), коммит `{sha[:7]}`. {tag}"
            self.gh.api("POST", f"/issues/{number}/comments", {"body": body})

    def active_runs(self, query=""):
        ids = []
        for status in ("queued", "in_progress"):
            got = self.gh.api("GET", f"/actions/runs?status={status}&per_page=100{query}")
            ids += [r["id"] for r in got["workflow_runs"]]
        return ids

    def sweep(self, heads):
        runs = []
        for status in ("queued", "in_progress"):
            runs += self.gh.api("GET", f"/actions/runs?status={status}&per_page=100")["workflow_runs"]
        for run_id in stale_runs(runs, heads):
            self.gh.api("POST", f"/actions/runs/{run_id}/{CANCEL}")
            self.log.append(f"прогон {run_id}: коммит уже не голова PR — отменён")

    def run(self):
        pulls = self.gh.api("GET", "/pulls?state=open&per_page=100")
        failed = 0
        for pr in pulls:
            try:
                self.tend(pr["number"])
            except urllib.error.HTTPError as err:
                failed += 1
                self.log.append(f"#{pr['number']}: ошибка API {err.code} {err.reason}")
        self.sweep({pr["head"]["sha"] for pr in pulls})
        return failed


def main():
    repo = os.environ["GITHUB_REPOSITORY"]
    dog = Watchdog(GitHub(repo, os.environ["GITHUB_TOKEN"]), repo, datetime.now(UTC))
    failed = dog.run()
    print("\n".join(dog.log))
    return 1 if failed else 0  # сам сторож не молчит: красный прогон — письмо владельцу cron


if __name__ == "__main__":
    sys.exit(main())
