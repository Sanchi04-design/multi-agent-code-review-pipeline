"""Tests for the fixer. complete_structured is replaced by a fake: no LLM calls.

`git apply --check` runs for real to prove our diffs are valid (it only reads files).
"""

import subprocess
from pathlib import Path
from typing import Any

import pytest

from code_review_pipeline import fixer
from code_review_pipeline.fixer import (
    FIXER_PROMPT,
    MAX_CHANGED_LINES,
    FileNotFixable,
    FixRejected,
    forbidden_reason,
    make_diff,
    propose_fix,
)
from code_review_pipeline.models import Finding, FixerOutput

SOURCE = """\
def last_items(items, n):
    start = len(items) - n
    start = start - 1
    return items[start:]
"""


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "app").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "app" / "items.py").write_text(SOURCE)
    (root / "tests" / "test_items.py").write_text("def test_last_items(): ...\n")
    return root


def finding(file: str = "app/items.py") -> Finding:
    return Finding(
        file=file,
        line_start=3,
        line_end=3,
        category="logic",
        severity="medium",
        confidence=0.9,
        explanation="Off-by-one: returns n + 1 items.",
    )


@pytest.fixture
def fake_llm(monkeypatch: pytest.MonkeyPatch):
    """Replace the gateway call; returns the given edit and records each call."""

    def install(old: str, new: str) -> list[dict[str, Any]]:
        calls: list[dict[str, Any]] = []

        def fake(
            system: str, user: str, response_model: type, model: str | None = None, name: str = ""
        ) -> Any:
            calls.append({"system": system, "user": user, "schema": response_model, "model": model})
            return FixerOutput(old_code=old, new_code=new, explanation="Remove the extra -1.")

        monkeypatch.setattr(fixer, "complete_structured", fake)
        return calls

    return install


def git_apply_check(repo: Path, diff: str) -> None:
    subprocess.run(["git", "apply", "--check", "-"], cwd=repo, input=diff, text=True, check=True)


def test_valid_edit_becomes_a_diff_git_can_apply(fake_llm, repo: Path) -> None:
    fake_llm("    start = start - 1\n", "")
    diff = propose_fix(finding(), repo)
    assert diff.startswith("--- a/app/items.py\n+++ b/app/items.py\n")
    assert "-    start = start - 1\n" in diff
    git_apply_check(repo, diff)
    assert (repo / "app" / "items.py").read_text() == SOURCE  # propose_fix never writes


def test_old_code_not_found_is_rejected(fake_llm, repo: Path) -> None:
    fake_llm("   13 | start = start - 1", "")  # copied with the line-number column
    with pytest.raises(FixRejected, match="not found"):
        propose_fix(finding(), repo)


def test_ambiguous_old_code_is_rejected(fake_llm, repo: Path) -> None:
    fake_llm("start", "begin")  # appears several times
    with pytest.raises(FixRejected, match="appears 4 times"):
        propose_fix(finding(), repo)


def test_edit_that_changes_nothing_is_rejected(fake_llm, repo: Path) -> None:
    fake_llm("    start = start - 1\n", "    start = start - 1\n")
    with pytest.raises(FixRejected, match="changes nothing"):
        propose_fix(finding(), repo)


def test_too_large_edit_is_rejected(fake_llm, repo: Path) -> None:
    fake_llm("    start = start - 1\n", "    x = 1\n" * (MAX_CHANGED_LINES + 5))
    with pytest.raises(FixRejected, match="the limit is 30"):
        propose_fix(finding(), repo)


@pytest.mark.parametrize(
    "path",
    [
        "tests/test_items.py",
        "app/test_items.py",
        "app/items_test.py",
        "conftest.py",
        ".github/workflows/ci.yml",
        ".gitlab-ci.yml",
        "uv.lock",
        "package-lock.json",
        ".env",
        ".env.local",
        "../outside.py",
        "/etc/passwd",
    ],
)
def test_forbidden_files_are_rejected_before_any_llm_call(fake_llm, repo: Path, path: str) -> None:
    calls = fake_llm("x", "y")
    assert forbidden_reason(path) is not None
    with pytest.raises(FileNotFixable):
        propose_fix(finding(file=path), repo)
    assert calls == []


def test_ordinary_source_files_are_allowed() -> None:
    assert forbidden_reason("app/items.py") is None
    assert forbidden_reason("src/pkg/testing_utils.py") is None  # "test" inside a name is fine


def test_symlink_out_of_the_repo_is_rejected(fake_llm, repo: Path, tmp_path: Path) -> None:
    outside = tmp_path / "secret.py"
    outside.write_text("TOKEN = 'x'\n")
    (repo / "app" / "link.py").symlink_to(outside)
    calls = fake_llm("x", "y")
    with pytest.raises(FileNotFixable, match="not a file inside the repository"):
        propose_fix(finding(file="app/link.py"), repo)
    assert calls == []


def test_file_without_final_newline_gives_a_valid_diff(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\ny = 2")  # no "\n" at the end
    diff = make_diff("a.py", "x = 1\ny = 2", "x = 1\ny = 3")
    assert "\\ No newline at end of file" in diff
    git_apply_check(tmp_path, diff)


def test_prompt_wiring(fake_llm, repo: Path) -> None:
    calls = fake_llm("    start = start - 1\n", "")
    propose_fix(finding(), repo, feedback="tests failed: AssertionError", model="gemini/m")
    call = calls[0]
    assert call["system"] == FIXER_PROMPT
    assert call["schema"] is FixerOutput
    assert call["model"] == "gemini/m"
    user = call["user"]
    assert '<file path="app/items.py">' in user
    assert "    3 |     start = start - 1" in user  # numbered with a " | " separator
    assert "Off-by-one" in user[user.index("<finding>") : user.index("</finding>")]
    assert "def test_last_items" in user[user.index("<tests>") : user.index("</tests>")]
    assert "AssertionError" in user[user.index("<previous_attempt>") :]


def test_no_tests_or_feedback_sections_when_absent(fake_llm, repo: Path) -> None:
    (repo / "tests" / "test_items.py").unlink()
    calls = fake_llm("    start = start - 1\n", "")
    propose_fix(finding(), repo)
    assert "<tests>" not in calls[0]["user"]
    assert "<previous_attempt>" not in calls[0]["user"]
