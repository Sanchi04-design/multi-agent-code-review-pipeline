"""Free checks that examples/demo_repo matches the seeded-bug diffs. No LLM, no Docker.

Nothing here runs the demo repo's code: it is code under review, run only in the sandbox.
`git apply --check` only reads files.
"""

import shutil
import subprocess
from pathlib import Path

import pytest
from exit_check_cases import DEMO_REPO, DEMO_TEST_CMDS, SEEDED_BUGS, SeededBug, read_example


@pytest.mark.parametrize("bug", SEEDED_BUGS, ids=lambda b: b.diff_name)
def test_diff_matches_demo_repo_line_for_line(bug: SeededBug, tmp_path: Path) -> None:
    """The repo is the diff's "after" side: undoing the diff applies exactly, no offset."""
    repo = tmp_path / "repo"
    shutil.copytree(DEMO_REPO, repo)
    check = subprocess.run(
        ["git", "apply", "-R", "--check", "-v", "-"],
        cwd=repo,
        input=read_example(bug.diff_name),
        capture_output=True,
        text=True,
        check=False,
    )
    assert check.returncode == 0, check.stderr
    assert "offset" not in check.stderr


@pytest.mark.parametrize("bug", SEEDED_BUGS, ids=lambda b: b.diff_name)
def test_each_bug_has_its_own_test_file(bug: SeededBug) -> None:
    test_file = DEMO_TEST_CMDS[bug.diff_name].split()[-1]
    assert test_file == f"tests/test_{Path(bug.file).stem}.py"  # what the fixer shows as context
    assert (DEMO_REPO / test_file).is_file()
