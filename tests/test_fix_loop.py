"""Tests for the fixer → sandbox retry loop. Both are fakes: no LLM, no Docker."""

from pathlib import Path
from typing import Any

import pytest

from code_review_pipeline import fix_loop
from code_review_pipeline.fix_loop import MAX_ATTEMPTS, fix_finding
from code_review_pipeline.fixer import FileNotFixable, FixRejected
from code_review_pipeline.gateway import LLMResponseError
from code_review_pipeline.models import Finding, TestResult
from code_review_pipeline.sandbox import SandboxError

REPO = Path("/repo")  # never touched: both collaborators are fakes

FINDING = Finding(
    file="app/items.py",
    line_start=3,
    line_end=3,
    category="logic",
    severity="medium",
    confidence=0.9,
    explanation="Off-by-one.",
)


def passed() -> TestResult:
    return TestResult(passed=True, exit_code=0, output_tail="1 passed")


def failed(output: str = "AssertionError: 4 != 5", timed_out: bool = False) -> TestResult:
    return TestResult(
        passed=False, exit_code=None if timed_out else 1, output_tail=output, timed_out=timed_out
    )


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch):
    """Queue what each fixer call and each sandbox run returns (or raises)."""

    def install(fixes: list[Any], results: list[Any]) -> dict[str, list[Any]]:
        log: dict[str, list[Any]] = {"fixer": [], "sandbox": []}

        def fake_fix(finding: Finding, repo: Path, feedback: str | None, model: str | None) -> str:
            log["fixer"].append({"feedback": feedback, "model": model})
            outcome = fixes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return str(outcome)

        def fake_run(repo: Path, patch: str, test_cmd: str) -> TestResult:
            log["sandbox"].append({"patch": patch, "test_cmd": test_cmd})
            outcome = results.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        monkeypatch.setattr(fix_loop, "propose_fix", fake_fix)
        monkeypatch.setattr(fix_loop, "run_tests", fake_run)
        monkeypatch.setattr(fix_loop, "analyze_file", lambda repo, path, patch="": [])
        return log

    return install


def test_passes_on_first_attempt(fakes) -> None:
    log = fakes(["DIFF-1"], [passed()])
    patch = fix_finding(FINDING, REPO, test_cmd="python -m pytest -x", model="gemini/m")
    assert (patch.status, patch.attempts, patch.diff) == ("passed", 1, "DIFF-1")
    assert patch.finding_id == FINDING.id
    assert log["sandbox"] == [{"patch": "DIFF-1", "test_cmd": "python -m pytest -x"}]
    assert log["fixer"][0] == {"feedback": None, "model": "gemini/m"}


def test_test_failure_is_fed_back_then_passes(fakes) -> None:
    log = fakes(["DIFF-1", "DIFF-2"], [failed("AssertionError: 4 != 5"), passed()])
    patch = fix_finding(FINDING, REPO)
    assert (patch.status, patch.attempts, patch.diff) == ("passed", 2, "DIFF-2")
    feedback = log["fixer"][1]["feedback"]
    assert "DIFF-1" in feedback and "AssertionError: 4 != 5" in feedback


def test_rejected_edit_is_fed_back_without_running_tests(fakes) -> None:
    log = fakes([FixRejected("old_code was not found"), "DIFF-2"], [passed()])
    patch = fix_finding(FINDING, REPO)
    assert (patch.status, patch.attempts) == ("passed", 2)
    assert "old_code was not found" in log["fixer"][1]["feedback"]
    assert len(log["sandbox"]) == 1  # only the second, valid edit was tested


def test_invalid_llm_reply_counts_as_an_attempt(fakes) -> None:
    log = fakes([LLMResponseError("bad JSON"), "DIFF-2"], [passed()])
    assert fix_finding(FINDING, REPO).attempts == 2
    assert "bad JSON" in log["fixer"][1]["feedback"]


def test_gives_up_after_max_attempts_keeping_last_diff(fakes) -> None:
    log = fakes(["D1", "D2", "D3"], [failed(), failed(), failed()])
    patch = fix_finding(FINDING, REPO)
    assert (patch.status, patch.attempts, patch.diff) == ("failed", MAX_ATTEMPTS, "D3")
    assert len(log["fixer"]) == MAX_ATTEMPTS


def test_all_edits_rejected_gives_failed_patch_without_diff(fakes) -> None:
    fakes([FixRejected("a"), FixRejected("b"), FixRejected("c")], [])
    patch = fix_finding(FINDING, REPO)
    assert (patch.status, patch.attempts, patch.diff) == ("failed", 3, "")


def test_file_that_may_not_be_edited_stops_at_once(fakes) -> None:
    log = fakes([FileNotFixable("tests/test_x.py: test files may not be edited")], [])
    patch = fix_finding(FINDING, REPO)
    assert (patch.status, patch.attempts, patch.diff) == ("failed", 0, "")
    assert len(log["fixer"]) == 1  # no retries


def test_timeout_is_reported_in_feedback(fakes) -> None:
    log = fakes(["D1", "D2"], [failed("...", timed_out=True), passed()])
    fix_finding(FINDING, REPO)
    assert "timed out" in log["fixer"][1]["feedback"]


def test_sandbox_error_stops_the_loop(fakes) -> None:
    fakes(["D1"], [SandboxError("docker command not found")])
    with pytest.raises(SandboxError):
        fix_finding(FINDING, REPO)


def test_custom_max_attempts(fakes) -> None:
    log = fakes(["D1"], [failed()])
    assert fix_finding(FINDING, REPO, max_attempts=1).attempts == 1
    assert len(log["fixer"]) == 1


# --- analyzer re-check after the tests pass (Phase 5) ------------------------------------

from code_review_pipeline.analyzers import AnalyzerError  # noqa: E402
from code_review_pipeline.models import ToolFinding  # noqa: E402


def problem(rule: str = "B602", line: int = 5) -> ToolFinding:
    return ToolFinding(
        tool="bandit", rule=rule, file="app/items.py", line_start=line, line_end=line,
        severity="high", message="subprocess call with shell=True",
    )  # fmt: skip


@pytest.fixture
def analyzers_say(monkeypatch: pytest.MonkeyPatch):
    """analyze_file returns ``before`` for the unpatched file and pops ``after`` per patch."""

    def install(before: Any, *after: Any) -> list[tuple[str, str]]:
        calls: list[tuple[str, str]] = []
        queue = list(after)

        def fake(repo: Path, path: str, patch: str = "") -> Any:
            calls.append((path, patch))
            outcome = queue.pop(0) if patch else before
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        monkeypatch.setattr(fix_loop, "analyze_file", fake)
        return calls

    return install


def test_passed_patch_is_checked_by_the_analyzers(fakes, analyzers_say) -> None:
    fakes(["D1"], [passed()])
    calls = analyzers_say([problem("B608")], [problem("B608", line=7)])  # same rule, moved
    patch = fix_finding(FINDING, REPO)
    assert (patch.status, patch.analyzers_checked) == ("passed", True)
    assert calls == [("app/items.py", ""), ("app/items.py", "D1")]


def test_patch_adding_a_problem_is_fed_back_then_fixed(fakes, analyzers_say) -> None:
    log = fakes(["D1", "D2"], [passed(), passed()])
    calls = analyzers_say([], [problem()], [])
    patch = fix_finding(FINDING, REPO)
    assert (patch.status, patch.attempts, patch.diff) == ("passed", 2, "D2")
    feedback = log["fixer"][1]["feedback"]
    assert "The tests passed, but the analyzers report new problems" in feedback
    assert "- bandit:B602 line 5: subprocess call with shell=True" in feedback
    assert sum(1 for _, p in calls if not p) == 1  # the unpatched file is analyzed once


def test_patch_that_always_adds_problems_fails(fakes, analyzers_say) -> None:
    fakes(["D1", "D2", "D3"], [passed(), passed(), passed()])
    analyzers_say([], [problem()], [problem()], [problem()])
    patch = fix_finding(FINDING, REPO)
    assert (patch.status, patch.diff) == ("failed", "D3")


def test_broken_analyzers_leave_the_decision_to_the_tests(fakes, analyzers_say, caplog) -> None:
    fakes(["D1"], [passed()])
    analyzers_say([], AnalyzerError("ruff failed (exit 2)"))
    patch = fix_finding(FINDING, REPO)
    assert (patch.status, patch.analyzers_checked) == ("passed", False)
    assert "Could not re-run the analyzers" in caplog.text


def test_non_python_file_is_not_analyzed(fakes, analyzers_say) -> None:
    fakes(["D1"], [passed()])
    calls = analyzers_say(None)
    patch = fix_finding(FINDING, REPO)
    assert (patch.status, patch.analyzers_checked) == ("passed", False)
    assert calls == [("app/items.py", "")]  # nothing to compare: no patched run
