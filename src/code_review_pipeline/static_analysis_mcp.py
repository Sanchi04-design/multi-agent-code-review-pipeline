"""static-analysis-mcp: Ruff and Bandit as MCP tools, run in the Docker sandbox.

The review graph calls the same functions directly (analyzers.py); this server lets any MCP
client use them too. Register it in Claude Code (PIPELINE = this repo's folder):
    claude mcp add --scope user static-analysis -- uv run --directory PIPELINE static-analysis-mcp
"""

import logging
from collections.abc import Callable
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field

from code_review_pipeline import analyzers
from code_review_pipeline.models import ToolFinding
from code_review_pipeline.sandbox import SandboxError

mcp = MCPServer(
    name="static-analysis",
    instructions=(
        "Deterministic Python analyzers, run read-only in a Docker sandbox: run_ruff (lint) "
        "and run_bandit (security). Pass a repository folder and the .py files to check."
    ),
)


class AnalyzerReport(BaseModel):
    """An analyzer's findings, plus the requested paths it did not check."""

    findings: list[ToolFinding]
    skipped: list[str] = Field(
        default_factory=list, description="Paths ignored: not .py files inside the repo."
    )


def _run(
    run: Callable[[Path, list[str]], list[ToolFinding]], repo_path: str, files: list[str]
) -> AnalyzerReport:
    repo = Path(repo_path).expanduser()
    if not repo.is_absolute() or not repo.is_dir():
        raise ToolError(f"repo_path must be an absolute path to a folder, got {repo_path!r}")
    checked = analyzers.python_files(repo, files)
    try:
        findings = run(repo, checked)
    except (analyzers.AnalyzerError, SandboxError) as e:
        raise ToolError(f"{type(e).__name__}: {e}") from e
    return AnalyzerReport(findings=findings, skipped=[f for f in files if f not in checked])


@mcp.tool()
def run_ruff(repo_path: str, files: list[str]) -> AnalyzerReport:
    """Lint Python files with Ruff, using the repository's own Ruff config.

    Args:
        repo_path: Absolute path to the repository folder.
        files: Paths of .py files relative to repo_path.
    """
    return _run(analyzers.run_ruff, repo_path, files)


@mcp.tool()
def run_bandit(repo_path: str, files: list[str]) -> AnalyzerReport:
    """Check Python files for common security problems with Bandit.

    Args:
        repo_path: Absolute path to the repository folder.
        files: Paths of .py files relative to repo_path.

    Bandit's results are often false alarms: its confidence is in each message.
    """
    return _run(analyzers.run_bandit, repo_path, files)


def main() -> None:
    """Entry point of `static-analysis-mcp`: serve over stdio (logs on stderr)."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
