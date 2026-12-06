"""Phase 5b exit check, part 1: repo RAG in a real review.

Excluded from normal runs. Run with: uv run pytest -m live -k phase5b -s
Needs GEMINI_API_KEY, REVIEW_MODEL_EXIT_CHECK and TEST_DATABASE_URL (a THROWAWAY database
in your Postgres + pgvector container; see README "Storage").

1. Index examples/demo_repo for real (one embedding request for its 17 chunks, or none if
   they are already stored with this model).
2. Review examples/sql_injection.diff with the demo repo as the code: one embedding request
   for the changed function, plus the usual reviewer and critic calls (up to 5).

Passes if: the repo context the logic and style reviewers got is similar code from the
repo (another function of app/users.py, not the changed function itself, at most one
test), it reached their prompts inside <repo_context>, and the seeded SQL injection is
still found. Part 2 (the Langfuse trace) is checked by hand; see README.
"""

import os
from typing import Any

import pytest
from dotenv import load_dotenv
from exit_check_cases import DEMO_REPO, SEEDED_BUGS, is_hit, read_example

from code_review_pipeline import graph, reviewer
from code_review_pipeline.code_index import index_repo
from code_review_pipeline.db import connect
from code_review_pipeline.models import SimilarChunk
from code_review_pipeline.repo_context import is_test_path

load_dotenv()
MODEL = os.environ.get("REVIEW_MODEL_EXIT_CHECK")
URL = os.environ.get("TEST_DATABASE_URL", "")

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.environ.get("GEMINI_API_KEY"), reason="GEMINI_API_KEY not set"),
    pytest.mark.skipif(not MODEL, reason="REVIEW_MODEL_EXIT_CHECK not set"),
    pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set"),
]


def test_phase5b_repo_context_in_a_real_review(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", URL)  # conftest blanks it; RAG reads this one

    with connect(URL) as conn:
        stats = index_repo(conn, DEMO_REPO)
    print(f"\n=== index: {stats.model_dump()}")
    assert stats.chunks == 17 and stats.skipped_files == 0

    # Record what the context step found and what each reviewer was sent.
    found: list[list[SimilarChunk]] = []
    real_find, real_complete = graph.find_repo_context, reviewer.complete_structured
    sent: dict[str, str] = {}

    def recording_find(*args: Any) -> list[SimilarChunk]:
        found.append(real_find(*args))
        return found[-1]

    def recording_complete(system: str, user: str, *args: Any, **kwargs: Any) -> Any:
        sent[kwargs["name"]] = user
        return real_complete(system, user, *args, **kwargs)

    monkeypatch.setattr(graph, "find_repo_context", recording_find)
    monkeypatch.setattr(reviewer, "complete_structured", recording_complete)

    report = graph.run_review(read_example("sql_injection.diff"), model=MODEL, code_dir=DEMO_REPO)

    [context] = found
    print("=== repo context:")
    for c in context:
        print(f"  {c.distance:.3f}  {c.path}:{c.symbol} (lines {c.start_line}-{c.end_line})")
    print("=== findings:")
    for f in report.findings:
        print(f"  {f.category}/{f.severity} {f.file}:{f.line_start}-{f.line_end} {f.source_tool}")

    names = {(c.path, c.symbol) for c in context}
    assert context, "no repo context was retrieved"
    assert ("app/users.py", "get_user_by_email") not in names  # not the changed function
    assert names & {("app/users.py", "count_users"), ("app/users.py", "get_connection")}
    assert sum(is_test_path(c.path) for c in context) <= 1
    for name in ("logic", "style"):
        assert "<repo_context>" in sent[name], f"{name} did not get the context"
    for name in ("security", "performance"):
        assert "<repo_context>" not in sent[name]

    hits = [f for f in report.findings if is_hit(f, SEEDED_BUGS[0])]
    assert hits, "the seeded SQL injection was not found"
