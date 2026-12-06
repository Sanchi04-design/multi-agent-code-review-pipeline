"""Opt-in tests that start REAL sandbox containers. No LLM, no cost, but they need Docker.

Run with: uv run pytest -m docker
Needs the image: docker build -t code-review-sandbox sandbox/
Each test writes a tiny repo whose tests check one isolation rule from INSIDE the container.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

from code_review_pipeline.sandbox import SANDBOX_IMAGE, run_tests


def _image_available() -> bool:
    if shutil.which("docker") is None:
        return False
    check = subprocess.run(
        ["docker", "image", "inspect", SANDBOX_IMAGE], capture_output=True, check=False
    )
    return check.returncode == 0


pytestmark = [
    pytest.mark.docker,
    pytest.mark.skipif(not _image_available(), reason=f"docker or image {SANDBOX_IMAGE} missing"),
]


def make_repo(tmp_path: Path, test_body: str, module: str = "") -> Path:
    root = tmp_path / "repo"
    (root / "tests").mkdir(parents=True, exist_ok=True)
    if module:
        (root / "calc.py").write_text(module)
    (root / "tests" / "test_check.py").write_text(test_body)
    return root


def test_failing_tests_then_patch_makes_them_pass(tmp_path: Path) -> None:
    repo = make_repo(
        tmp_path,
        "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        module="def add(a, b):\n    return a - b\n",
    )
    assert not run_tests(repo).passed
    patch = (
        "--- a/calc.py\n+++ b/calc.py\n@@ -1,2 +1,2 @@\n def add(a, b):\n"
        "-    return a - b\n+    return a + b\n"
    )
    assert run_tests(repo, patch).passed


def test_no_network(tmp_path: Path) -> None:
    repo = make_repo(
        tmp_path,
        "import socket, pytest\n\n"
        "def test_cannot_connect():\n"
        "    with pytest.raises(OSError):\n"
        "        socket.create_connection(('1.1.1.1', 53), timeout=3)\n",
    )
    result = run_tests(repo)
    assert result.passed, result.output_tail


def test_host_secrets_are_not_visible(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "must-not-leak")  # set on the host...
    (tmp_path / "repo").mkdir()
    (tmp_path / "repo" / ".env").write_text("GEMINI_API_KEY=must-not-leak\n")
    repo = make_repo(
        tmp_path,
        "import os, pathlib\n\n"
        "def test_no_secrets():\n"
        "    assert 'GEMINI_API_KEY' not in os.environ\n"  # ...but not inside
        "    assert not pathlib.Path('.env').exists()\n",
    )
    result = run_tests(repo)
    assert result.passed, result.output_tail


def test_runs_as_nobody_on_a_read_only_copy(tmp_path: Path) -> None:
    repo = make_repo(
        tmp_path,
        "import os, pytest\n\n"
        "def test_not_root():\n"
        "    assert os.getuid() == 65534\n\n"
        "def test_repo_is_read_only():\n"
        "    with pytest.raises(OSError):\n"
        "        open('new_file.txt', 'w')\n",
    )
    result = run_tests(repo)
    assert result.passed, result.output_tail


def test_timeout_stops_the_container(tmp_path: Path) -> None:
    repo = make_repo(tmp_path, "import time\n\ndef test_slow():\n    time.sleep(60)\n")
    result = run_tests(repo, timeout_s=5)
    assert result.timed_out and not result.passed
    running = subprocess.run(
        ["docker", "ps", "-q", "--filter", "name=crp-sandbox-"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert running.stdout.strip() == ""  # nothing left running
