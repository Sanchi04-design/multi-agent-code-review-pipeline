"""Tests for the PR job. GitHub, the review graph and the sandbox are fakes: no network,
no LLM, no Docker. checkout_pr runs real git against a local repo (fetch + checkout only)."""

import subprocess
from pathlib import Path
from typing import Any

import pytest
from exit_check_cases import read_example

from code_review_pipeline import pr_job
from code_review_pipeline.models import Finding, PullRequestSnapshot, ReviewReport
from code_review_pipeline.pr_job import PRJobError, checkout_pr, review_pull_request
from code_review_pipeline.publisher import build_review

DIFF = read_example("sql_injection.diff")
SHA = "a" * 40
TOKEN = "ghs_" + "x" * 36
FINDING = Finding(
    file="app/users.py",
    line_start=13,
    line_end=14,
    category="security",
    severity="high",
    confidence=0.9,
    explanation="SQL injection.",
)
REPORT = ReviewReport(findings=[FINDING])


class FakeApp:
    def repo(self, full_name: str) -> str:
        return f"repo:{full_name}"

    def installation_token(self, full_name: str) -> str:
        return TOKEN


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    log: dict[str, Any] = {"head_now": SHA, "diff": DIFF, "posted": None, "checkout": None}
    monkeypatch.setattr(pr_job, "load_dotenv", lambda: None)
    monkeypatch.delenv("AUTO_FIX", raising=False)
    monkeypatch.delenv("PR_TEST_CMD", raising=False)

    def fake_fetch(repo: str, number: int) -> PullRequestSnapshot:
        return PullRequestSnapshot(repo="octo/demo", number=number, head_sha=SHA, diff=log["diff"])

    def fake_checkout(remote: str, number: int, sha: str, dest: Path, token: str | None) -> None:
        log["checkout"] = {"remote": remote, "number": number, "sha": sha, "token": token}
        (dest / "marker.txt").write_text("checked out")

    def fake_review(
        diff: str, model: str | None, repo: Path | None, test_cmd: str, code_dir: Path
    ) -> ReviewReport:
        log["review"] = {
            "diff": diff, "model": model, "repo": repo, "test_cmd": test_cmd, "code_dir": code_dir
        }  # fmt: skip
        log["repo_had_checkout"] = (code_dir / "marker.txt").exists()
        return REPORT

    def fake_post(repo: str, number: int, head_sha: str, payload: Any) -> None:
        log["posted"] = {"repo": repo, "number": number, "sha": head_sha, "payload": payload}

    monkeypatch.setattr(pr_job, "fetch_pull_request", fake_fetch)
    monkeypatch.setattr(pr_job, "checkout_pr", fake_checkout)
    monkeypatch.setattr(pr_job, "run_review", fake_review)
    monkeypatch.setattr(pr_job, "current_head_sha", lambda repo, number: log["head_now"])
    monkeypatch.setattr(pr_job, "post_review", fake_post)
    return log


def run(**kwargs: Any) -> pr_job.PRJobResult:
    return review_pull_request("octo/demo", 7, app=FakeApp(), **kwargs)  # type: ignore[arg-type]


def test_reviews_fixes_and_posts_on_the_reviewed_commit(fakes) -> None:
    result = run(model="gemini/m")
    assert result.status == "posted"
    assert fakes["checkout"] == {
        "remote": "https://github.com/octo/demo.git",
        "number": 7,
        "sha": SHA,
        "token": TOKEN,
    }
    assert fakes["repo_had_checkout"]  # the review ran on the checkout...
    assert not fakes["review"]["repo"].exists()  # ...which is deleted afterwards
    assert fakes["review"]["diff"] == DIFF
    assert fakes["review"]["model"] == "gemini/m"
    assert fakes["review"]["test_cmd"] == "python -m pytest -q"
    assert fakes["posted"]["sha"] == SHA
    assert fakes["posted"]["payload"] == build_review(REPORT, DIFF) == result.review


def test_stale_head_is_not_posted(fakes) -> None:
    fakes["head_now"] = "b" * 40
    result = run()
    assert result.status == "stale"
    assert fakes["posted"] is None


def test_dry_run_builds_but_does_not_post(fakes) -> None:
    result = run(dry_run=True)
    assert result.status == "dry_run"
    assert result.review is not None
    assert fakes["posted"] is None


def test_no_fix_still_checks_out_for_the_analyzers(fakes) -> None:
    run(auto_fix=False)
    assert fakes["checkout"] is not None and fakes["repo_had_checkout"]
    assert fakes["review"]["repo"] is None  # nothing is fixed
    assert fakes["review"]["code_dir"] is not None


def test_auto_fix_and_test_cmd_come_from_env(fakes, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PR_TEST_CMD", "python -m pytest -q tests/unit")
    run()
    assert fakes["review"]["test_cmd"] == "python -m pytest -q tests/unit"
    monkeypatch.setenv("AUTO_FIX", "false")
    run()
    assert fakes["review"]["repo"] is None


def test_pr_without_text_changes_is_not_reviewed(fakes) -> None:
    fakes["diff"] = ""
    result = run()
    assert result.status == "no_changes"
    assert "review" not in fakes and fakes["posted"] is None


def test_checkout_failure_stops_before_posting(fakes, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*args: Any) -> None:
        raise PRJobError("git fetch failed")

    monkeypatch.setattr(pr_job, "checkout_pr", broken)
    with pytest.raises(PRJobError):
        run()
    assert fakes["posted"] is None


# --- checkout_pr against a real local git repo -----------------------------------------


def git(cwd: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        cwd=cwd, capture_output=True, text=True, check=True,
    )  # fmt: skip
    return done.stdout.strip()


@pytest.fixture
def origin(tmp_path: Path) -> tuple[Path, str]:
    """A repo whose refs/pull/7/head points at a commit, like GitHub's PR refs."""
    root = tmp_path / "origin"
    root.mkdir()
    git(root, "init", "-q")
    (root / "app.py").write_text("x = 1\n")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "pr head")
    sha = git(root, "rev-parse", "HEAD")
    git(root, "update-ref", "refs/pull/7/head", sha)
    return root, sha


def test_checkout_fetches_the_pr_head(origin: tuple[Path, str], tmp_path: Path) -> None:
    root, sha = origin
    dest = tmp_path / "checkout"
    dest.mkdir()
    checkout_pr(f"file://{root}", 7, sha, dest, token=None)
    assert (dest / "app.py").read_text() == "x = 1\n"
    assert git(dest, "rev-parse", "HEAD") == sha


def test_checkout_refuses_a_moved_head(origin: tuple[Path, str], tmp_path: Path) -> None:
    root, _ = origin
    dest = tmp_path / "checkout"
    dest.mkdir()
    with pytest.raises(PRJobError, match="moved"):
        checkout_pr(f"file://{root}", 7, "f" * 40, dest, token=None)
    assert not (dest / "app.py").exists()


def test_token_goes_in_env_not_argv(
    origin: tuple[Path, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, sha = origin
    calls: list[tuple[list[str], dict[str, str]]] = []
    real_run = subprocess.run

    def spy(args: list[str], **kwargs: Any) -> Any:
        calls.append((args, kwargs["env"]))
        return real_run(args, **kwargs)

    monkeypatch.setattr(pr_job.subprocess, "run", spy)
    dest = tmp_path / "checkout"
    dest.mkdir()
    checkout_pr(f"file://{root}", 7, sha, dest, token=TOKEN)
    assert all(TOKEN not in " ".join(args) for args, _ in calls)
    env = calls[0][1]
    assert env["GIT_CONFIG_KEY_0"] == "http.https://github.com/.extraheader"
    assert env["GIT_CONFIG_VALUE_0"].startswith("AUTHORIZATION: basic ")
    assert env["GIT_CONFIG_GLOBAL"] and env["GIT_TERMINAL_PROMPT"] == "0"
    assert "GEMINI_API_KEY" not in env  # git gets a minimal environment


def test_git_failure_is_a_job_error(tmp_path: Path) -> None:
    dest = tmp_path / "checkout"
    dest.mkdir()
    with pytest.raises(PRJobError, match="git fetch failed"):
        checkout_pr(f"file://{tmp_path}/missing", 7, SHA, dest, token=None)


def test_job_for_an_old_head_is_skipped(fakes) -> None:
    """A queued job whose commit was superseded by a newer push does nothing."""
    result = run(expected_head_sha="b" * 40)
    assert result.status == "stale"
    assert "review" not in fakes and fakes["checkout"] is None and fakes["posted"] is None


def test_job_for_the_current_head_runs(fakes) -> None:
    assert run(expected_head_sha=SHA).status == "posted"


def test_review_is_recorded_with_the_head_sha(fakes, monkeypatch: pytest.MonkeyPatch) -> None:
    recorded: list[Any] = []
    monkeypatch.setattr(pr_job, "record_run", lambda run, report: recorded.append((run, report)))
    run(model="gemini/m", auto_fix=False, dry_run=True)
    [(record, report)] = recorded
    assert (record.source, record.target, record.head_sha) == ("pr", "octo/demo#7", SHA)
    assert (record.model, record.fix) == ("gemini/m", False)
    assert report == REPORT
