"""Sandbox: run a command (the repo's tests, an analyzer) on a copy of a repo, with an
optional patch applied, inside a locked-down container.

This is the ONLY place code under review is executed. The steps:
1. Copy the repo to a temp folder (skipping .git, virtualenvs, caches and .env files).
2. Apply the patch there with `git apply` on the host. Applying a patch runs no code.
3. `docker run` the command on that copy with no network, no host environment
   variables, a non-root user, a read-only filesystem, CPU/memory/process limits and a
   time limit. The container is deleted afterwards (--rm) or killed on timeout.

Build the image once: docker build -t code-review-sandbox sandbox/
"""

import shlex
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

from code_review_pipeline.models import TestResult

SANDBOX_IMAGE = "code-review-sandbox"
DEFAULT_TEST_CMD = "python -m pytest -q"  # "-m" puts the repo root on the import path
SANDBOX_TIMEOUT_S = 120
OUTPUT_TAIL_CHARS = 3000

# Never copied into the sandbox: version control, local environments, caches and secrets.
_IGNORED = shutil.ignore_patterns(
    ".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    "node_modules", ".env", ".env.*",
)  # fmt: skip


class SandboxError(Exception):
    """The sandbox itself could not run (Docker missing, image missing, daemon error)."""


def _tail(text: str) -> str:
    return text[-OUTPUT_TAIL_CHARS:]


def _docker(
    args: list[str], timeout: float | None, merge_stderr: bool = True
) -> subprocess.CompletedProcess[str]:
    """Run a docker CLI command. stderr is merged into stdout unless merge_stderr=False."""
    return subprocess.run(
        ["docker", *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT if merge_stderr else subprocess.PIPE,
        text=True,
        errors="replace",
        timeout=timeout,
        check=False,
    )


def _apply_patch(work: Path, patch: str) -> str | None:
    """Apply a unified diff inside ``work``. Returns git's error text, or None on success."""
    result = subprocess.run(
        ["git", "apply", "--whitespace=nowarn", "-"],
        cwd=work,
        input=patch,
        capture_output=True,
        text=True,
        check=False,
    )
    return None if result.returncode == 0 else (result.stderr or result.stdout).strip()


def docker_run_args(work: Path, argv: list[str], name: str) -> list[str]:
    """The `docker run` arguments: every isolation setting lives here."""
    return [
        "run",
        "--rm",
        "--name", name,
        "--pull", "never",  # only our locally built image, never one from a registry
        "--network", "none",  # no internet, no access to the host's network
        "--memory", "512m",
        "--memory-swap", "512m",  # same as --memory: no extra swap
        "--cpus", "1",
        "--pids-limit", "256",  # stops fork bombs
        "--user", "65534:65534",  # "nobody", not root
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--read-only",  # the container's own filesystem is read-only...
        "--tmpfs", "/tmp:rw,size=64m",  # ...except a small scratch /tmp
        "--volume", f"{work}:/work:ro",  # the patched copy, read-only
        "--workdir", "/work",
        # Docker passes no host environment variables unless asked; these are the only ones.
        "--env", "HOME=/tmp",
        "--env", "PYTHONDONTWRITEBYTECODE=1",
        "--env", "PYTEST_ADDOPTS=-p no:cacheprovider",
        SANDBOX_IMAGE,
        *argv,
    ]  # fmt: skip


@dataclass(frozen=True)
class SandboxResult:
    """What a command printed and how it ended. exit_code is None if it never finished."""

    exit_code: int | None
    stdout: str  # with stderr merged in, unless merge_stderr=False
    stderr: str = ""
    timed_out: bool = False
    patch_error: str | None = None  # set if the patch didn't apply (the command didn't run)


def run_in_sandbox(
    repo: Path,
    argv: list[str],
    patch: str = "",
    timeout_s: float = SANDBOX_TIMEOUT_S,
    merge_stderr: bool = True,
) -> SandboxResult:
    """Run ``argv`` in the sandbox on a copy of ``repo`` with ``patch`` applied.

    Raises SandboxError only if Docker itself can't run the container.
    """
    with tempfile.TemporaryDirectory(prefix="crp-sandbox-") as tmp:
        work = Path(tmp) / "repo"
        # symlinks=True copies links as links instead of following them, so a link in the
        # repo can't pull host files (e.g. ~/.ssh) into the sandbox.
        shutil.copytree(repo, work, symlinks=True, ignore=_IGNORED)

        if patch:
            error = _apply_patch(work, patch)
            if error is not None:
                return SandboxResult(exit_code=None, stdout="", patch_error=error)

        name = f"crp-sandbox-{uuid.uuid4().hex[:12]}"
        try:
            result = _docker(
                docker_run_args(work, argv, name), timeout=timeout_s, merge_stderr=merge_stderr
            )
        except FileNotFoundError as e:
            raise SandboxError("docker command not found: install Docker (e.g. OrbStack)") from e
        except subprocess.TimeoutExpired as e:
            _docker(["kill", name], timeout=30)  # the CLI timed out; stop the container too
            output = e.output if isinstance(e.output, str) else ""
            return SandboxResult(exit_code=None, stdout=output, timed_out=True)

    if result.returncode == 125:  # docker's own error code: the container never started
        message = _tail(result.stdout + (result.stderr or "")).strip()
        raise SandboxError(f"docker could not start the sandbox: {message}")
    return SandboxResult(
        exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr or ""
    )


def run_tests(
    repo: Path,
    patch: str = "",
    test_cmd: str = DEFAULT_TEST_CMD,
    timeout_s: float = SANDBOX_TIMEOUT_S,
) -> TestResult:
    """Run ``test_cmd`` on a copy of ``repo`` with ``patch`` applied.

    A patch that doesn't apply or tests that fail give ``passed=False`` (the fixer can try
    again). Raises SandboxError only if Docker itself can't run the container.
    """
    result = run_in_sandbox(repo, shlex.split(test_cmd), patch, timeout_s)
    if result.patch_error is not None:
        return TestResult(
            passed=False,
            exit_code=None,
            output_tail=_tail(f"patch did not apply: {result.patch_error}"),
        )
    if result.timed_out:
        return TestResult(
            passed=False,
            exit_code=None,
            output_tail=_tail(f"{result.stdout}\ntests timed out after {timeout_s:g}s"),
            timed_out=True,
        )
    return TestResult(
        passed=result.exit_code == 0,
        exit_code=result.exit_code,
        output_tail=_tail(result.stdout),
    )
