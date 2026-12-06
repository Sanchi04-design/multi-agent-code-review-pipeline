"""Tests for static-analysis-mcp through the MCP SDK's in-process client. The analyzers are
fakes: no Docker."""

from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from code_review_pipeline import static_analysis_mcp
from code_review_pipeline.analyzers import AnalyzerError
from code_review_pipeline.models import ToolFinding
from code_review_pipeline.static_analysis_mcp import AnalyzerReport

pytestmark = pytest.mark.anyio

FINDING = ToolFinding(
    tool="bandit", rule="B608", file="app/users.py", line_start=13, line_end=13,
    severity="medium", message="Possible SQL injection (confidence: low)",
)  # fmt: skip


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "users.py").write_text("x = 1\n")
    return tmp_path


@pytest.fixture
def fake_analyzers(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Path, list[str]]]:
    calls: list[tuple[str, Path, list[str]]] = []

    def make(name: str) -> Any:
        def run(repo: Path, files: list[str]) -> list[ToolFinding]:
            calls.append((name, repo, files))
            return [FINDING] if name == "bandit" else []

        return run

    monkeypatch.setattr(static_analysis_mcp.analyzers, "run_bandit", make("bandit"))
    monkeypatch.setattr(static_analysis_mcp.analyzers, "run_ruff", make("ruff"))
    return calls


async def call(tool: str, arguments: dict[str, Any]) -> Any:
    async with Client(static_analysis_mcp.mcp) as client:
        return await client.call_tool(tool, arguments)


async def test_lists_both_tools() -> None:
    async with Client(static_analysis_mcp.mcp) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == {"run_ruff", "run_bandit"}
    assert tools["run_bandit"].input_schema["required"] == ["repo_path", "files"]


async def test_run_bandit_returns_findings_and_skipped_paths(fake_analyzers, repo: Path) -> None:
    files = ["app/users.py", "README.md", "../outside.py"]
    result = await call("run_bandit", {"repo_path": str(repo), "files": files})
    report = AnalyzerReport.model_validate(result.structured_content)
    assert report.findings == [FINDING]
    assert report.skipped == ["README.md", "../outside.py"]
    assert fake_analyzers == [("bandit", repo, ["app/users.py"])]


async def test_run_ruff(fake_analyzers, repo: Path) -> None:
    result = await call("run_ruff", {"repo_path": str(repo), "files": ["app/users.py"]})
    assert AnalyzerReport.model_validate(result.structured_content).findings == []
    assert fake_analyzers[0][0] == "ruff"


@pytest.mark.parametrize("path", ["relative", "/does/not/exist"])
async def test_bad_repo_path_is_a_tool_error(fake_analyzers, path: str) -> None:
    result = await call("run_ruff", {"repo_path": path, "files": ["a.py"]})
    assert result.is_error and "absolute path to a folder" in result.content[0].text
    assert fake_analyzers == []


async def test_analyzer_failure_is_a_tool_error(monkeypatch, repo: Path) -> None:
    def broken(repo: Path, files: list[str]) -> list[ToolFinding]:
        raise AnalyzerError("ruff failed (exit 2): invalid config")

    monkeypatch.setattr(static_analysis_mcp.analyzers, "run_ruff", broken)
    result = await call("run_ruff", {"repo_path": str(repo), "files": ["app/users.py"]})
    assert result.is_error and "invalid config" in result.content[0].text
