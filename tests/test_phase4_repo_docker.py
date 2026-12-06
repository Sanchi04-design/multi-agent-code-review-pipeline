"""Opt-in: the Phase 4 test repo is a fair exit check. Run with: uv run pytest -m docker

With the DEFAULT test command (the whole suite, as the PR job runs it): main passes, each bug
branch fails, and the bug's reference fix makes it pass. Tests run only in the sandbox.
"""

import subprocess
from pathlib import Path

import pytest
from test_demo_repo_docker import REFERENCE_FIXES
from test_phase4_repo import BRANCHES, SCRIPT, git
from test_sandbox_docker import pytestmark as docker_marks

from code_review_pipeline.fixer import make_diff
from code_review_pipeline.sandbox import run_tests

pytestmark = docker_marks
DIFF_FOR_BRANCH = {"sql-injection": "sql_injection.diff", "off-by-one": "off_by_one.diff"}


@pytest.fixture(scope="module")
def repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    dest = tmp_path_factory.mktemp("p4d") / "repo"
    subprocess.run([str(SCRIPT), str(dest)], capture_output=True, check=True)
    return dest


def test_main_passes(repo: Path) -> None:
    git(repo, "switch", "-q", "main")
    result = run_tests(repo)
    assert result.passed, result.output_tail


@pytest.mark.parametrize("branch", BRANCHES)
def test_branch_fails_and_reference_fix_passes(repo: Path, branch: str) -> None:
    git(repo, "switch", "-q", branch)
    assert not run_tests(repo).passed
    path = BRANCHES[branch]
    text = (repo / path).read_text()
    old, new = REFERENCE_FIXES[DIFF_FOR_BRANCH[branch]]
    result = run_tests(repo, make_diff(path, text, text.replace(old, new)))
    assert result.passed, result.output_tail
