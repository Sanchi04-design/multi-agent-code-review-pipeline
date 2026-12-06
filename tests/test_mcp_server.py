"""Tests for codereview-mcp, through the MCP SDK's in-process client (the real protocol
path, no subprocess). The review graph is a fake: no LLM, no Docker. git runs for real on a
temp repo (read-only commands)."""

import subprocess
from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from code_review_pipeline import mcp_server
from code_review_pipeline.gateway import LLMResponseError
from code_review_pipeline.models import Finding, ReviewReport

pytestmark = pytest.mark.anyio

FINDING = Finding(
    file="app.py",
    line_start=2,
    line_end=2,
    category="logic",
    severity="medium",
    confidence=0.8,
    explanation="Wrong operator.",
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def fake_review(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake(diff_text: str, repo: Path | None, test_cmd: str, code_dir: Path) -> ReviewReport:
        calls.append({"diff": diff_text, "repo": repo, "test_cmd": test_cmd, "code_dir": code_dir})
        return ReviewReport(findings=[FINDING])

    monkeypatch.setattr(mcp_server, "run_review", fake)
    return calls


def git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        cwd=repo, capture_output=True, check=True,
    )  # fmt: skip


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A git repo with one commit, then an uncommitted change and an untracked file."""
    root = tmp_path / "project"
    (root / "pkg").mkdir(parents=True)
    (root / "app.py").write_text("def add(a, b):\n    return a + b\n")
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "init")
    (root / "app.py").write_text("def add(a, b):\n    return a - b\n")
    (root / "notes.py").write_text("untracked = True\n")
    return root


async def call(arguments: dict[str, Any]) -> Any:
    async with Client(mcp_server.mcp) as client:
        return await client.call_tool("review_diff", arguments)


async def test_lists_review_diff_with_its_schema() -> None:
    async with Client(mcp_server.mcp) as client:
        [tool] = (await client.list_tools()).tools
    assert tool.name == "review_diff"
    assert tool.input_schema["required"] == ["repo_path"]
    assert set(tool.input_schema["properties"]) == {"repo_path", "diff", "fix", "test_cmd"}
    assert "findings" in tool.output_schema["properties"]  # structured ReviewReport output
    assert "uncommitted changes" in tool.description


async def test_reviews_uncommitted_changes(fake_review, repo: Path) -> None:
    result = await call({"repo_path": str(repo)})
    assert not result.is_error
    assert ReviewReport.model_validate(result.structured_content).findings == [FINDING]
    [review] = fake_review
    assert "-    return a + b\n+    return a - b" in review["diff"]
    assert "notes.py" not in review["diff"]  # untracked files are not included
    assert review["repo"] is None  # no fixing unless asked
    assert review["code_dir"] == repo.resolve()  # but the analyzers always read the repo


async def test_subfolder_resolves_to_the_repo_root(fake_review, repo: Path) -> None:
    await call({"repo_path": str(repo / "pkg"), "fix": True})
    assert fake_review[0]["repo"] == repo.resolve()


async def test_given_diff_is_reviewed_as_is(fake_review, repo: Path) -> None:
    diff = "--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n"
    await call({"repo_path": str(repo), "diff": diff})
    assert fake_review[0]["diff"] == diff


async def test_fix_passes_the_repo_and_test_command(fake_review, repo: Path) -> None:
    await call({"repo_path": str(repo), "fix": True, "test_cmd": "python -m pytest -q tests"})
    assert fake_review[0]["repo"] == repo.resolve()
    assert fake_review[0]["test_cmd"] == "python -m pytest -q tests"
    await call({"repo_path": str(repo), "fix": True})
    assert fake_review[1]["test_cmd"] == "python -m pytest -q"


async def test_no_changes_means_no_review(fake_review, repo: Path) -> None:
    git(repo, "checkout", "-q", "--", "app.py")
    result = await call({"repo_path": str(repo)})
    assert ReviewReport.model_validate(result.structured_content).findings == []
    assert fake_review == []


@pytest.mark.parametrize(
    ("path", "message"),
    [("relative/path", "absolute path"), ("/does/not/exist", "not a folder")],
)
async def test_bad_repo_path_is_a_tool_error(fake_review, path: str, message: str) -> None:
    result = await call({"repo_path": path})
    assert result.is_error and message in result.content[0].text
    assert fake_review == []


async def test_folder_that_is_not_a_git_repo(fake_review, tmp_path: Path) -> None:
    result = await call({"repo_path": str(tmp_path)})
    assert result.is_error and "git rev-parse failed" in result.content[0].text


async def test_review_error_reaches_the_client_without_secrets(
    monkeypatch: pytest.MonkeyPatch, repo: Path
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "secret-test-key")

    def broken(diff_text: str, repo: Path | None, test_cmd: str, code_dir: Path) -> ReviewReport:
        raise LLMResponseError("bad reply for key secret-test-key")

    monkeypatch.setattr(mcp_server, "run_review", broken)
    result = await call({"repo_path": str(repo)})
    assert result.is_error
    text = result.content[0].text
    assert "LLMResponseError: bad reply" in text and "secret-test-key" not in text


async def test_review_is_recorded(fake_review, repo: Path, monkeypatch) -> None:
    recorded: list[Any] = []
    monkeypatch.setattr(mcp_server, "record_run", lambda run, report: recorded.append(run))
    await call({"repo_path": str(repo)})
    [run] = recorded
    assert (run.source, run.target, run.model, run.fix) == ("mcp", str(repo.resolve()), None, False)
