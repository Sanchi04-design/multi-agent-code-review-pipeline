"""Opt-in: Ruff and Bandit really run in the sandbox. Run with: uv run pytest -m docker"""

from pathlib import Path

from exit_check_cases import DEMO_REPO
from test_sandbox_docker import pytestmark as docker_marks

from code_review_pipeline.analyzers import run_bandit, run_ruff

pytestmark = docker_marks


def test_bandit_flags_the_seeded_sql_injection() -> None:
    findings = run_bandit(DEMO_REPO, ["app/users.py", "app/pagination.py"])
    assert [(f.rule, f.file, f.line_start) for f in findings] == [("B608", "app/users.py", 13)]


def test_ruff_flags_an_unused_import(tmp_path: Path) -> None:
    (tmp_path / "m.py").write_text("import os\n\nX = 1\n")
    findings = run_ruff(tmp_path, ["m.py"])
    assert [(f.rule, f.file, f.line_start) for f in findings] == [("F401", "m.py", 1)]


def test_clean_file_has_no_findings(tmp_path: Path) -> None:
    (tmp_path / "ok.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n")
    assert run_ruff(tmp_path, ["ok.py"]) == [] and run_bandit(tmp_path, ["ok.py"]) == []


def test_patch_adding_a_shell_call_is_a_new_problem(tmp_path: Path) -> None:
    from code_review_pipeline.analyzers import analyze_file, new_problems
    from code_review_pipeline.fixer import make_diff

    old = "def run(cmd: str) -> str:\n    return cmd\n"
    new = (
        "import subprocess\n\n\n"
        "def run(cmd: str) -> int:\n    return subprocess.call(cmd, shell=True)\n"
    )
    (tmp_path / "tool.py").write_text(old)
    before = analyze_file(tmp_path, "tool.py")
    after = analyze_file(tmp_path, "tool.py", make_diff("tool.py", old, new))
    assert before == [] and after is not None
    assert {f.rule for f in new_problems(before, after)} >= {"B602"}  # shell=True
    assert (tmp_path / "tool.py").read_text() == old  # the patch only touched a copy
