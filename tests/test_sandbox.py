"""Tests for the sandbox with `docker` replaced by a fake: fast, and no container is started.

`git apply` runs for real (it only edits files in a temp copy; no code under review runs).
"""

import subprocess
from pathlib import Path
from typing import Any

import pytest

from code_review_pipeline import sandbox
from code_review_pipeline.sandbox import (
    OUTPUT_TAIL_CHARS,
    SANDBOX_IMAGE,
    SandboxError,
    docker_run_args,
    run_tests,
)

PATCH = """\
--- a/calc.py
+++ b/calc.py
@@ -1,2 +1,2 @@
 def add(a, b):
-    return a - b
+    return a + b
"""


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "tests").mkdir(parents=True)
    (root / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    (root / "tests" / "test_calc.py").write_text("def test_add(): ...\n")
    (root / ".env").write_text("GEMINI_API_KEY=secret\n")
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text("[core]\n")
    return root


class FakeDocker:
    """Stands in for `docker ...`. While "running", it looks at the mounted copy."""

    def __init__(self, returncode: int = 0, output: str = "1 passed", raise_: Any = None):
        self.returncode, self.output, self.raise_ = returncode, output, raise_
        self.calls: list[list[str]] = []
        self.seen_files: dict[str, str] = {}

    def __call__(
        self, args: list[str], timeout: float | None, merge_stderr: bool = True
    ) -> subprocess.CompletedProcess[str]:
        self.calls.append(args)
        if args[0] == "run":
            mount = args[args.index("--volume") + 1]
            work = Path(mount.split(":")[0])
            self.seen_files = {
                str(p.relative_to(work)): p.read_text() for p in work.rglob("*") if p.is_file()
            }
            if self.raise_ is not None:
                raise self.raise_
        return subprocess.CompletedProcess(args, self.returncode, stdout=self.output)


def install(monkeypatch: pytest.MonkeyPatch, fake: FakeDocker) -> FakeDocker:
    monkeypatch.setattr(sandbox, "_docker", fake)
    return fake


def test_docker_run_args_lock_down_the_container(tmp_path: Path) -> None:
    args = docker_run_args(tmp_path, ["python", "-m", "pytest", "-q"], "crp-test")
    joined = " ".join(args)
    for flag in [
        "--rm",
        "--pull never",
        "--network none",
        "--memory 512m",
        "--pids-limit 256",
        "--user 65534:65534",
        "--cap-drop ALL",
        "--read-only",
        f"--volume {tmp_path}:/work:ro",
    ]:
        assert flag in joined, flag
    assert args[-5:] == [SANDBOX_IMAGE, "python", "-m", "pytest", "-q"]
    # Only our three variables are set; nothing like an API key is passed in.
    envs = [args[i + 1] for i, a in enumerate(args) if a == "--env"]
    allowed = {"HOME", "PYTHONDONTWRITEBYTECODE", "PYTEST_ADDOPTS"}
    assert {e.split("=")[0] for e in envs} == allowed


def test_passing_tests(monkeypatch, repo: Path) -> None:
    install(monkeypatch, FakeDocker(returncode=0, output="1 passed"))
    result = run_tests(repo)
    assert result.passed and result.exit_code == 0
    assert "1 passed" in result.output_tail


def test_failing_tests(monkeypatch, repo: Path) -> None:
    install(monkeypatch, FakeDocker(returncode=1, output="1 failed"))
    result = run_tests(repo)
    assert not result.passed and result.exit_code == 1


def test_patch_is_applied_to_the_copy_not_the_repo(monkeypatch, repo: Path) -> None:
    fake = install(monkeypatch, FakeDocker())
    run_tests(repo, PATCH)
    assert "return a + b" in fake.seen_files["calc.py"]  # the sandbox saw the patched file
    assert "return a - b" in (repo / "calc.py").read_text()  # the real repo is untouched


def test_secrets_and_git_are_not_copied(monkeypatch, repo: Path) -> None:
    fake = install(monkeypatch, FakeDocker())
    run_tests(repo)
    assert ".env" not in fake.seen_files
    assert not any(name.startswith(".git") for name in fake.seen_files)
    assert "tests/test_calc.py" in fake.seen_files


def test_patch_that_does_not_apply_fails_without_docker(monkeypatch, repo: Path) -> None:
    fake = install(monkeypatch, FakeDocker())
    bad = PATCH.replace("return a - b", "return a * b")  # context doesn't match the file
    result = run_tests(repo, bad)
    assert not result.passed and result.exit_code is None
    assert result.output_tail.startswith("patch did not apply")
    assert fake.calls == []


def test_timeout_kills_the_container(monkeypatch, repo: Path) -> None:
    fake = install(monkeypatch, FakeDocker(raise_=subprocess.TimeoutExpired("docker", 5)))
    result = run_tests(repo, timeout_s=5)
    assert result.timed_out and not result.passed and result.exit_code is None
    run_name = fake.calls[0][fake.calls[0].index("--name") + 1]
    assert fake.calls[1] == ["kill", run_name]


def test_missing_docker_raises_sandbox_error(monkeypatch, repo: Path) -> None:
    install(monkeypatch, FakeDocker(raise_=FileNotFoundError("docker")))
    with pytest.raises(SandboxError, match="docker command not found"):
        run_tests(repo)


def test_docker_error_125_raises_sandbox_error(monkeypatch, repo: Path) -> None:
    msg = "Unable to find image 'code-review-sandbox:latest' locally"
    install(monkeypatch, FakeDocker(returncode=125, output=msg))
    with pytest.raises(SandboxError, match="Unable to find image"):
        run_tests(repo)


def test_output_is_cut_to_the_tail(monkeypatch, repo: Path) -> None:
    install(monkeypatch, FakeDocker(returncode=1, output="x" * 10_000 + "END"))
    result = run_tests(repo)
    assert len(result.output_tail) == OUTPUT_TAIL_CHARS
    assert result.output_tail.endswith("END")
