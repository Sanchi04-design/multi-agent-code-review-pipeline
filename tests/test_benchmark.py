"""Checks of the benchmark's format, with no Docker and no model: every case loads, and its
diffs agree with its repo. Only `git apply --check` runs (it reads files, nothing executes).
Whether the tests fail on the bug and pass with the fix: test_benchmark_docker.py."""

import shutil
import subprocess
from pathlib import Path

import pytest
from pydantic import ValidationError

from code_review_pipeline.benchmark import BENCHMARK_DIR, Case, is_hit, load_case, load_cases
from code_review_pipeline.diff_parser import parse_diff, visible_lines
from code_review_pipeline.models import Finding

CASES = load_cases()


def test_benchmark_has_bug_and_clean_cases() -> None:
    names = {c.name for c in CASES}
    assert {"sql_injection", "off_by_one", "clean_pairwise_loop"} <= names
    assert any(c.kind == "bug" for c in CASES) and any(c.kind == "clean" for c in CASES)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_case_shape(case: Case) -> None:
    files = [p for p in case.folder.rglob("*") if p.is_file() or p.is_symlink()]
    assert not any(p.is_symlink() for p in files)
    assert not any(p.name.startswith(".env") or p.name == "__pycache__" for p in files)
    assert (case.repo / "tests").is_dir(), "every case has its own tests"
    assert (case.fix_diff is not None) == (case.kind == "bug")


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_change_diff_matches_the_repo(case: Case, tmp_path: Path) -> None:
    files = parse_diff(case.change_diff)
    assert files, "change.diff is empty"
    for f in files:
        assert (case.repo / f.path).is_file(), f"{f.path} is not in repo/"
    # repo/ is the AFTER side: undoing the change must apply cleanly.
    work = tmp_path / "repo"
    shutil.copytree(case.repo, work)
    git_apply(work, case.change_diff, "-R", "--check")


@pytest.mark.parametrize("case", [c for c in CASES if c.kind == "bug"], ids=lambda c: c.name)
def test_bug_lines_are_changed_lines_and_the_fix_applies(case: Case, tmp_path: Path) -> None:
    assert case.file is not None
    visible = visible_lines(parse_diff(case.change_diff))
    assert set(case.lines) <= visible.get(case.file, set()), "bug lines must be shown in the diff"
    work = tmp_path / "repo"
    shutil.copytree(case.repo, work)
    assert case.fix_diff is not None
    git_apply(work, case.fix_diff, "--check")
    assert {f.path for f in parse_diff(case.fix_diff)} == {case.file}


def git_apply(repo: Path, diff: str, *flags: str) -> None:
    done = subprocess.run(
        ["git", "apply", *flags, "-"], cwd=repo, input=diff, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr


def test_case_json_must_match_its_kind(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="bug case needs"):
        Case(name="x", kind="bug", description="d", folder=tmp_path)
    with pytest.raises(ValidationError, match="clean case has no"):
        Case(name="x", kind="clean", description="d", file="a.py", folder=tmp_path)
    with pytest.raises(ValidationError):
        Case(name="x", kind="clean", description="d", typo=1, folder=tmp_path)  # type: ignore[call-arg]


def test_load_case_uses_the_folder_name() -> None:
    case = load_case(BENCHMARK_DIR / "sql_injection")
    assert (case.name, case.category, case.file, case.lines) == (
        "sql_injection", "security", "app/users.py", [13, 14]
    )  # fmt: skip
    assert case.test_cmd == "python -m pytest -q"


def finding(file: str = "app/users.py", category: str = "security", start: int = 12,
            end: int = 13) -> Finding:  # fmt: skip
    return Finding(file=file, line_start=start, line_end=end, category=category,  # type: ignore[arg-type]
                   severity="high", confidence=0.9, explanation="x")  # fmt: skip


def test_is_hit() -> None:
    bug = load_case(BENCHMARK_DIR / "sql_injection")
    assert is_hit(finding(), bug)  # touches line 13
    assert not is_hit(finding(start=1, end=12), bug)  # wrong lines
    assert not is_hit(finding(category="logic"), bug)  # wrong category
    assert not is_hit(finding(file="app/other.py"), bug)
    assert not is_hit(finding(), load_case(BENCHMARK_DIR / "clean_path_check"))


def test_benchmark_size_and_mix() -> None:
    bugs = [c for c in CASES if c.kind == "bug"]
    assert (len(bugs), len(CASES) - len(bugs)) == (14, 6)
    categories = sorted(c.category or "" for c in bugs)
    assert categories.count("security") == 6 and categories.count("logic") == 6
    detection_only = {c.name for c in bugs if not c.tests_catch_bug}
    assert detection_only == {"n_plus_one_query", "quadratic_dedupe"}
    assert all(c.category == "performance" for c in bugs if not c.tests_catch_bug)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_no_hints_left_in_the_code(case: Case) -> None:
    """The code under review must not tell the reviewer where the bug is."""
    for path in case.repo.rglob("*.py"):
        text = path.read_text()
        assert "<<BUG" not in text and "# BUG" not in text.upper(), path


def test_only_bug_cases_can_be_detection_only(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        Case(name="x", kind="clean", description="d", tests_catch_bug=False, folder=tmp_path)
