"""db.py against a real Postgres with pgvector. Opt-in: uv run pytest -m postgres

Needs TEST_DATABASE_URL pointing at a THROWAWAY database (see README "Storage"): the
schema is created there, and each test's rows are rolled back afterwards.
"""

import os
from collections.abc import Iterator

import psycopg
import pytest

from code_review_pipeline.db import RunRecord, connect, save_run
from code_review_pipeline.models import Finding, Patch, ReviewReport

URL = os.environ.get("TEST_DATABASE_URL", "")

pytestmark = [
    pytest.mark.postgres,
    pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set"),
]

FINDING = Finding(
    file="app/users.py", line_start=13, line_end=14, category="security", severity="critical",
    confidence=1.0, explanation="SQL injection.", suggested_fix="Use a placeholder.",
    source_tool="bandit:B608",
)  # fmt: skip
PATCH = Patch(
    finding_id=FINDING.id, diff="--- a/app/users.py\n+++ b/app/users.py\n", attempts=2,
    status="passed", analyzers_checked=True,
)  # fmt: skip
RUN = RunRecord(
    source="pr", target="octo/demo#7", head_sha="a" * 40, model="gemini/m", fix=True,
    duration_ms=1234,
)  # fmt: skip


@pytest.fixture
def conn() -> Iterator[psycopg.Connection[tuple[object, ...]]]:
    with connect(URL) as conn, conn.transaction(force_rollback=True):
        yield conn  # save_run's transaction becomes a savepoint inside this one


def test_schema_is_idempotent_and_has_pgvector() -> None:
    with connect(URL) as first, connect(URL) as second:  # CREATE ... IF NOT EXISTS twice
        assert first.execute("SELECT 1 FROM pg_extension WHERE extname = 'vector'").fetchone()
        assert second.execute("SELECT '[1,2,3]'::vector").fetchone() is not None


def test_run_findings_and_patches_round_trip(conn) -> None:
    run_id = save_run(conn, RUN, ReviewReport(findings=[FINDING], patches=[PATCH]))
    run = conn.execute(
        "SELECT source, target, head_sha, model, fix, duration_ms FROM review_runs WHERE id = %s",
        (run_id,),
    ).fetchone()
    assert run == ("pr", "octo/demo#7", "a" * 40, "gemini/m", True, 1234)
    finding = conn.execute(
        "SELECT finding_id, file, line_start, line_end, category, severity, confidence,"
        " source_tool FROM findings WHERE run_id = %s",
        (run_id,),
    ).fetchall()
    assert finding == [
        (FINDING.id, "app/users.py", 13, 14, "security", "critical", 1.0, "bandit:B608")
    ]
    patch = conn.execute(
        "SELECT finding_id, attempts, status, analyzers_checked FROM patches WHERE run_id = %s",
        (run_id,),
    ).fetchall()
    assert patch == [(FINDING.id, 2, "passed", True)]


def test_run_with_no_findings(conn) -> None:
    run_id = save_run(conn, RUN, ReviewReport(findings=[]))
    count = conn.execute("SELECT count(*) FROM findings WHERE run_id = %s", (run_id,)).fetchone()
    assert count == (0,)


def test_a_bad_row_saves_nothing(conn) -> None:
    orphan = PATCH.model_copy(update={"finding_id": "not-a-finding"})
    before = conn.execute("SELECT count(*) FROM review_runs").fetchone()
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        save_run(conn, RUN, ReviewReport(findings=[FINDING], patches=[orphan]))
    assert conn.execute("SELECT count(*) FROM review_runs").fetchone() == before  # all or nothing


def test_deleting_a_run_deletes_its_rows(conn) -> None:
    run_id = save_run(conn, RUN, ReviewReport(findings=[FINDING], patches=[PATCH]))
    conn.execute("DELETE FROM review_runs WHERE id = %s", (run_id,))
    left = conn.execute(
        "SELECT (SELECT count(*) FROM findings WHERE run_id = %(id)s)"
        " + (SELECT count(*) FROM patches WHERE run_id = %(id)s)",
        {"id": run_id},
    ).fetchone()
    assert left == (0,)
