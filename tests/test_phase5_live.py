"""Phase 5 exit check: review_diff works through MCP, over real stdio, like Claude Code.

Excluded from normal runs. Run with: uv run pytest -m live -k "phase5 and not phase5b" -s
Starts `codereview-mcp` as a subprocess with the MCP SDK's stdio client (exactly how an IDE
starts it), then asks it to review a repo's UNCOMMITTED changes: the SQL-injection branch's
users.py checked out over a clean main. One review: up to 5 Gemini calls to
REVIEW_MODEL_EXIT_CHECK. Docker is optional (without it there are no Bandit hints).

Passes if: the server lists review_diff, the call succeeds, and the structured report has
the seeded SQL injection (security, app/users.py lines 13-14).
"""

import os
import subprocess
from pathlib import Path

import anyio
import pytest
from dotenv import load_dotenv
from exit_check_cases import SEEDED_BUGS, is_hit
from mcp import Client
from mcp.client.stdio import StdioServerParameters
from test_phase4_repo import SCRIPT

from code_review_pipeline.models import ReviewReport

load_dotenv()
MODEL = os.environ.get("REVIEW_MODEL_EXIT_CHECK")
PROJECT = Path(__file__).parent.parent

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.environ.get("GEMINI_API_KEY"), reason="GEMINI_API_KEY not set"),
    pytest.mark.skipif(not MODEL, reason="REVIEW_MODEL_EXIT_CHECK not set"),
]


@pytest.fixture
def repo_with_uncommitted_bug(tmp_path: Path) -> Path:
    """main = correct code; app/users.py from the sql-injection branch, not committed."""
    repo = tmp_path / "project"
    subprocess.run([str(SCRIPT), str(repo)], capture_output=True, check=True)
    subprocess.run(
        ["git", "checkout", "-q", "sql-injection", "--", "app/users.py"], cwd=repo, check=True
    )
    return repo


async def _review_over_stdio(repo: Path) -> tuple[list[str], ReviewReport]:
    params = StdioServerParameters(
        command="uv",
        args=["run", "--directory", str(PROJECT), "codereview-mcp"],
        env={"REVIEW_MODEL_DEV": str(MODEL)},  # the server reads the key from .env itself
    )
    async with Client(params, read_timeout_seconds=600) as client:
        tools = [t.name for t in (await client.list_tools()).tools]
        result = await client.call_tool("review_diff", {"repo_path": str(repo)})
    assert not result.is_error, result.content
    return tools, ReviewReport.model_validate(result.structured_content)


def test_phase5_review_diff_over_stdio(repo_with_uncommitted_bug: Path) -> None:
    tools, report = anyio.run(_review_over_stdio, repo_with_uncommitted_bug)
    print(f"\n=== codereview-mcp over stdio ({MODEL})\n  tools: {tools}")
    print(report.model_dump_json(indent=2))
    assert "review_diff" in tools
    bug = SEEDED_BUGS[0]  # sql_injection: security, app/users.py lines 13-14
    hits = [f for f in report.findings if is_hit(f, bug)]
    assert hits, "the seeded SQL injection was not reported"
    print(f"  seeded bug found; source_tool: {[f.source_tool for f in hits]}")
