"""Free checks for scripts/make_phase4_test_repo.sh. It only runs git; no repo code runs."""

import subprocess
from pathlib import Path

import pytest
from exit_check_cases import DEMO_REPO, SEEDED_BUGS

SCRIPT = Path(__file__).parent.parent / "scripts" / "make_phase4_test_repo.sh"
BRANCHES = {"sql-injection": "app/users.py", "off-by-one": "app/pagination.py"}


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()


@pytest.fixture(scope="module")
def repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    dest = tmp_path_factory.mktemp("p4") / "repo"
    subprocess.run([str(SCRIPT), str(dest)], capture_output=True, check=True)
    return dest


def test_branches(repo: Path) -> None:
    assert set(git(repo, "branch", "--format=%(refname:short)").split()) == {"main", *BRANCHES}
    assert git(repo, "status", "--porcelain") == ""


@pytest.mark.parametrize("branch", BRANCHES)
def test_each_branch_adds_one_bug_in_one_file(repo: Path, branch: str) -> None:
    bug_file = BRANCHES[branch]
    assert git(repo, "diff", "--name-only", "main", branch) == bug_file
    # The buggy file is the demo repo's, so the seeded-bug line numbers hold on the PR.
    assert git(repo, "show", f"{branch}:{bug_file}") + "\n" == (DEMO_REPO / bug_file).read_text()
    assert {b.file for b in SEEDED_BUGS} == set(BRANCHES.values())


def test_refuses_an_existing_folder(tmp_path: Path) -> None:
    done = subprocess.run([str(SCRIPT), str(tmp_path)], capture_output=True, text=True)
    assert done.returncode == 1 and "already exists" in done.stderr
