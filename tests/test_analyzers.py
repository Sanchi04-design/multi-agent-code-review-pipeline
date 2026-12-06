"""Tests for the analyzers with the sandbox replaced by a fake that prints canned tool JSON
(captured from real Ruff 0.17.6 / Bandit 1.9.4 runs). No Docker."""

import json
from pathlib import Path
from typing import Any

import pytest

from code_review_pipeline import analyzers
from code_review_pipeline.analyzers import AnalyzerError, python_files, run_bandit, run_ruff
from code_review_pipeline.models import ToolFinding
from code_review_pipeline.sandbox import SandboxResult

RUFF_ITEM = {
    "code": "F401",
    "filename": "/work/app/m.py",
    "location": {"column": 8, "row": 1},
    "end_location": {"column": 10, "row": 1},
    "message": "`os` imported but unused",
}
BANDIT_ITEM = {
    "filename": "./app/users.py",
    "issue_confidence": "LOW",
    "issue_severity": "MEDIUM",
    "issue_text": "Possible SQL injection vector through string-based query construction.",
    "line_number": 13,
    "line_range": [13],
    "test_id": "B608",
}


@pytest.fixture
def sandbox(monkeypatch: pytest.MonkeyPatch):
    """Make run_in_sandbox return a given result and record what it was asked to run."""

    def install(stdout: Any = "", exit_code: int | None = 0, **extra: Any) -> list[dict]:
        calls: list[dict] = []
        text = stdout if isinstance(stdout, str) else json.dumps(stdout)

        def fake(repo: Path, argv: list[str], **kwargs: Any) -> SandboxResult:
            calls.append({"repo": repo, "argv": argv, **kwargs})
            return SandboxResult(exit_code=exit_code, stdout=text, **extra)

        monkeypatch.setattr(analyzers, "run_in_sandbox", fake)
        return calls

    return install


def test_ruff_findings(sandbox) -> None:
    calls = sandbox([RUFF_ITEM])
    findings = run_ruff(Path("/repo"), ["app/m.py"])
    assert findings == [
        ToolFinding(
            tool="ruff", rule="F401", file="app/m.py", line_start=1, line_end=1,
            severity="low", message="`os` imported but unused",
        )
    ]  # fmt: skip
    assert findings[0].source_tool == "ruff:F401"
    argv = calls[0]["argv"]
    assert argv[:2] == ["ruff", "check"] and argv[-2:] == ["--", "app/m.py"]
    assert calls[0]["merge_stderr"] is False  # JSON on stdout must stay clean


def test_ruff_syntax_error_has_no_code(sandbox) -> None:
    sandbox([RUFF_ITEM | {"code": None, "message": "SyntaxError: Expected ':'"}])
    assert run_ruff(Path("/repo"), ["app/m.py"])[0].rule == "syntax"


def test_bandit_findings(sandbox) -> None:
    calls = sandbox({"errors": [], "results": [BANDIT_ITEM]}, exit_code=1)  # 1 = issues
    [finding] = run_bandit(Path("/repo"), ["app/users.py"])
    assert (finding.rule, finding.file, finding.line_start, finding.line_end) == (
        "B608", "app/users.py", 13, 13,
    )  # fmt: skip
    assert finding.severity == "medium"
    assert finding.message.endswith("(confidence: low)")
    assert finding.source_tool == "bandit:B608"
    assert calls[0]["argv"][-2:] == ["--", "app/users.py"]


def test_bandit_multi_line_range(sandbox) -> None:
    sandbox({"errors": [], "results": [BANDIT_ITEM | {"line_range": [13, 15]}]}, exit_code=1)
    [finding] = run_bandit(Path("/repo"), ["app/users.py"])
    assert (finding.line_start, finding.line_end) == (13, 15)


def test_no_files_means_no_container(sandbox) -> None:
    calls = sandbox([])
    assert run_ruff(Path("/repo"), []) == [] and run_bandit(Path("/repo"), []) == []
    assert calls == []


@pytest.mark.parametrize(
    ("result", "message"),
    [
        ({"stdout": "", "exit_code": 2, "stderr": "ruff: invalid config"}, "failed \\(exit 2\\)"),
        ({"stdout": "", "exit_code": None, "timed_out": True}, "timed out"),
        ({"stdout": "not json"}, "not JSON"),
        ({"stdout": {"a": 1}}, "not a JSON list"),
        ({"stdout": [{"code": "F401"}]}, "unexpected ruff output"),
    ],
)
def test_ruff_failures_raise_analyzer_error(sandbox, result: dict, message: str) -> None:
    sandbox(**result)
    with pytest.raises(AnalyzerError, match=message):
        run_ruff(Path("/repo"), ["app/m.py"])


def test_bandit_scan_errors_raise(sandbox) -> None:
    sandbox({"errors": [{"filename": "app/x.py", "reason": "syntax error"}], "results": []})
    with pytest.raises(AnalyzerError, match="could not scan"):
        run_bandit(Path("/repo"), ["app/x.py"])


def test_python_files_keeps_only_real_py_files_in_the_repo(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "app").mkdir(parents=True)
    (repo / "app" / "a.py").write_text("x = 1\n")
    (repo / "app" / "notes.md").write_text("hi\n")
    (repo / "-rf.py").write_text("x = 1\n")
    (tmp_path / "outside.py").write_text("x = 1\n")
    (repo / "app" / "link.py").symlink_to(tmp_path / "outside.py")
    paths = [
        "app/a.py", "app/a.py",  # duplicate
        "app/notes.md",  # not Python
        "app/deleted.py",  # not in the repo (e.g. deleted by the diff)
        "../outside.py", "/etc/x.py", "-rf.py",  # outside / absolute / looks like an option
        "app/link.py",  # symlink out of the repo
    ]  # fmt: skip
    assert python_files(repo, paths) == ["app/a.py"]


# --- re-checking a patched file (Phase 5 step 4) -------------------------------------------

from code_review_pipeline.analyzers import analyze_file, new_problems  # noqa: E402


def tf(rule: str, line: int = 1, tool: str = "bandit") -> ToolFinding:
    return ToolFinding(
        tool=tool, rule=rule, file="a.py", line_start=line, line_end=line,
        severity="low", message="m",
    )  # fmt: skip


def test_new_problems_compares_rule_counts_not_lines() -> None:
    before = [tf("B608", 3), tf("F401", 1, "ruff")]
    after = [tf("B608", 9), tf("B608", 12), tf("B602", 4)]  # lines moved; one more B608
    assert [(f.rule, f.line_start) for f in new_problems(before, after)] == [
        ("B608", 12), ("B602", 4),
    ]  # fmt: skip
    assert new_problems(before, []) == []  # fixing problems is never "new"


def test_patch_is_applied_before_analyzing(sandbox) -> None:
    calls = sandbox([])
    run_ruff(Path("/repo"), ["app/m.py"], patch="PATCH")
    assert calls[0]["patch"] == "PATCH"


def test_patch_that_does_not_apply_is_an_analyzer_error(sandbox) -> None:
    sandbox("", exit_code=None, patch_error="corrupt patch")
    with pytest.raises(AnalyzerError, match="patch did not apply"):
        run_bandit(Path("/repo"), ["app/users.py"], patch="BAD")


def test_analyze_file_runs_both_tools_or_none(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n")
    (tmp_path / "notes.md").write_text("hi\n")
    calls: list[tuple[str, list[str], str]] = []
    monkeypatch.setattr(
        analyzers, "run_bandit", lambda r, f, p="": calls.append(("bandit", f, p)) or [tf("B1")]
    )
    monkeypatch.setattr(
        analyzers, "run_ruff", lambda r, f, p="": calls.append(("ruff", f, p)) or [tf("F1")]
    )
    assert analyze_file(tmp_path, "notes.md") is None and calls == []
    assert [f.rule for f in analyze_file(tmp_path, "a.py", "P") or []] == ["B1", "F1"]
    assert calls == [("bandit", ["a.py"], "P"), ("ruff", ["a.py"], "P")]
