"""The Phase 2 review graph, built with LangGraph.

    START ─ analyze ─ context ─┬─ security ────┐
                               ├─ logic ───────┤
                               ├─ performance ─┼─ aggregate ─ critic ─┬─ END   (no repo given)
                               └─ style ───────┘                      └─ fix ─ END   (--fix)

``analyze`` runs Ruff and Bandit in the sandbox on the changed files, if a checkout of the
code is given (``code_dir``); the security reviewer gets Bandit's results and the style
reviewer Ruff's, as hints. ``context`` looks up similar code in the repo's code index
(repo RAG, only with DATABASE_URL and an index) for the logic and style reviewers.
The four specialists then run in parallel (at most MAX_CONCURRENCY at a time). Each
returns its findings; the ``operator.add`` reducer joins the four lists. ``aggregate``
runs once all four are done, then the critic. If a repo was given, ``fix`` tries to fix
each accepted finding, one at a time, and checks every patch with the repo's tests in the
Docker sandbox.
"""

import logging
import operator
import os
from pathlib import Path
from typing import Annotated, Any, TypedDict

from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from code_review_pipeline.aggregator import dedupe
from code_review_pipeline.analyzers import AnalyzerError, python_files, run_bandit, run_ruff
from code_review_pipeline.critic import MIN_CONFIDENCE, critique
from code_review_pipeline.diff_parser import parse_diff
from code_review_pipeline.fix_loop import fix_finding
from code_review_pipeline.models import (
    Finding,
    Patch,
    ReviewReport,
    ReviewRun,
    SimilarChunk,
    ToolFinding,
)
from code_review_pipeline.repo_context import find_repo_context
from code_review_pipeline.reviewer import SPECIALISTS, Specialist, review_diff
from code_review_pipeline.sandbox import DEFAULT_TEST_CMD, SandboxError
from code_review_pipeline.tracing import review_trace

logger = logging.getLogger(__name__)

MAX_CONCURRENCY_ENV = "MAX_CONCURRENCY"
DEFAULT_MAX_CONCURRENCY = 2  # gentle on the free tier: 2 reviewer calls at a time


class ReviewState(TypedDict):
    """Shared state that every node reads from and writes to."""

    diff_text: str
    code_dir: Path | None  # checkout of the changed code, for the analyzers; None = skip
    tool_findings: list[ToolFinding]
    repo_context: list[SimilarChunk]  # empty unless RAG is on and the repo is indexed
    model: str | None
    min_confidence: float
    findings: Annotated[list[Finding], operator.add]  # each specialist appends its list
    deduped: list[Finding]
    accepted: list[Finding]
    repo: Path | None  # the checked-out repo the diff applies to; None = don't fix
    test_cmd: str
    patches: list[Patch]


class _ReviewerNode:
    """A graph node that runs one specialist on the diff."""

    def __init__(self, specialist: Specialist) -> None:
        self.specialist = specialist

    def __call__(self, state: ReviewState) -> dict[str, Any]:
        findings = review_diff(
            state["diff_text"],
            self.specialist,
            state["model"],
            state["tool_findings"],
            state["repo_context"],
        )
        return {"findings": findings}


def _analyze(state: ReviewState) -> dict[str, Any]:
    """Run the analyzers once on the changed Python files. If one fails (or Docker is not
    available) the review goes on without its hints: they help, they are not required."""
    code_dir = state["code_dir"]
    if code_dir is None:
        return {"tool_findings": []}
    changed = [f.path for f in parse_diff(state["diff_text"]) if not f.is_removed_file]
    files = python_files(code_dir, changed)
    found: list[ToolFinding] = []
    for name, analyzer in (("bandit", run_bandit), ("ruff", run_ruff)):
        try:
            found += analyzer(code_dir, files)
        except (AnalyzerError, SandboxError) as e:
            logger.warning("Reviewing without %s hints: %s", name, e)
    return {"tool_findings": found}


def _context(state: ReviewState) -> dict[str, Any]:
    """Similar code from the repo's index for the logic and style reviewers. Empty (and the
    review unchanged) without DATABASE_URL, a checkout or an index."""
    context = find_repo_context(state["diff_text"], state["code_dir"])
    if context:
        logger.info("Repo context: %s", ", ".join(f"{c.path}:{c.symbol}" for c in context))
    return {"repo_context": context}


def _aggregate(state: ReviewState) -> dict[str, Any]:
    # Written to a separate key: returning "findings" would be *added* by the reducer.
    return {"deduped": dedupe(state["findings"])}


def _critic(state: ReviewState) -> dict[str, Any]:
    accepted = critique(
        state["diff_text"], state["deduped"], state["min_confidence"], state["model"]
    )
    return {"accepted": accepted}


def _after_critic(state: ReviewState) -> str:
    """Conditional edge: go on to ``fix`` only if a repo was given."""
    return "fix" if state["repo"] is not None else END


def _fix(state: ReviewState) -> dict[str, Any]:
    repo = state["repo"]
    assert repo is not None  # _after_critic only routes here with a repo
    # One finding at a time: each fix is tested against the original repo on its own.
    patches = [
        fix_finding(finding, repo, state["test_cmd"], state["model"])
        for finding in state["accepted"]
    ]
    return {"patches": patches}


def build_graph() -> CompiledStateGraph[ReviewState, None, ReviewState, ReviewState]:
    graph = StateGraph(ReviewState)
    graph.add_node("analyze", _analyze)
    graph.add_node("context", _context)
    graph.add_edge(START, "analyze")
    graph.add_edge("analyze", "context")
    for specialist in SPECIALISTS:
        graph.add_node(specialist.name, _ReviewerNode(specialist))
        graph.add_edge("context", specialist.name)
        graph.add_edge(specialist.name, "aggregate")
    graph.add_node("aggregate", _aggregate)
    graph.add_node("critic", _critic)
    graph.add_node("fix", _fix)
    graph.add_edge("aggregate", "critic")
    graph.add_conditional_edges("critic", _after_critic, ["fix", END])
    graph.add_edge("fix", END)
    return graph.compile()


def max_concurrency_from_env() -> int:
    """Read MAX_CONCURRENCY (from .env or the environment); default 2."""
    load_dotenv()
    raw = os.environ.get(MAX_CONCURRENCY_ENV, str(DEFAULT_MAX_CONCURRENCY))
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 1:
        raise ValueError(f"{MAX_CONCURRENCY_ENV} must be a whole number >= 1, got {raw!r}")
    return value


def run_review(
    diff_text: str,
    model: str | None = None,
    min_confidence: float = MIN_CONFIDENCE,
    max_concurrency: int | None = None,
    repo: Path | None = None,
    test_cmd: str = DEFAULT_TEST_CMD,
    code_dir: Path | None = None,
) -> ReviewReport:
    """Review the diff; return the findings the critic accepts.

    With ``repo`` (the checkout the diff applies to), also try to fix each accepted finding
    and verify the patch with ``test_cmd`` in the sandbox; the report then has ``patches``.
    ``code_dir`` (default: ``repo``) is the checkout the analyzers read; without either,
    the reviewers get no analyzer hints.
    """
    return run_review_detailed(
        diff_text, model, min_confidence, max_concurrency, repo, test_cmd, code_dir
    ).report


def run_review_detailed(
    diff_text: str,
    model: str | None = None,
    min_confidence: float = MIN_CONFIDENCE,
    max_concurrency: int | None = None,
    repo: Path | None = None,
    test_cmd: str = DEFAULT_TEST_CMD,
    code_dir: Path | None = None,
) -> ReviewRun:
    """Like run_review, but also returns the deduplicated findings before the critic.

    With ``repo`` (the checkout the diff applies to), also try to fix each accepted finding
    and verify the patch with ``test_cmd`` in the sandbox; the report then has ``patches``.
    ``code_dir`` (default: ``repo``) is the checkout the analyzers read; without either,
    the reviewers get no analyzer hints.
    """
    state: ReviewState = {
        "diff_text": diff_text,
        "code_dir": code_dir or repo,
        "tool_findings": [],
        "repo_context": [],
        "model": model,
        "min_confidence": min_confidence,
        "findings": [],
        "deduped": [],
        "accepted": [],
        "repo": repo,
        "test_cmd": test_cmd,
        "patches": [],
    }
    limit = max_concurrency or max_concurrency_from_env()
    with review_trace(
        "review", fix=repo is not None, analyzers=code_dir is not None or repo is not None
    ):
        result = build_graph().invoke(state, config={"max_concurrency": limit})
    report = ReviewReport(findings=result["accepted"], patches=result["patches"])
    return ReviewRun(
        report=report, pre_critic=result["deduped"], repo_context=result["repo_context"]
    )
