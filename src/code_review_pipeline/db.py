"""Postgres storage (opt-in): every review run, with its findings and patches.

Set DATABASE_URL in .env (e.g. postgresql://crp:PASSWORD@localhost:5432/crp) to turn it on.
Without it nothing is stored and nothing changes. Storage never decides a review: if the
database is down, the run is logged as not saved and the review still returns.

Plain SQL through psycopg (no ORM). The schema is created with CREATE ... IF NOT EXISTS
on connect, so there is no migration step yet. ``code_chunks`` (with a pgvector column) is
filled by code_index.py.
"""

import logging
import os
import time
from typing import Literal

import psycopg
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from code_review_pipeline.gateway import DEFAULT_MODEL_ENV, EMBEDDING_DIM
from code_review_pipeline.models import ReviewReport

logger = logging.getLogger(__name__)

DATABASE_URL_ENV = "DATABASE_URL"
CONNECT_TIMEOUT_S = 5

SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS review_runs (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    created_at  timestamptz NOT NULL DEFAULT now(),
    source      text NOT NULL CHECK (source IN ('cli', 'pr', 'mcp')),
    target      text NOT NULL,
    head_sha    text,
    model       text NOT NULL,
    fix         boolean NOT NULL,
    duration_ms integer NOT NULL
);

CREATE TABLE IF NOT EXISTS findings (
    run_id        bigint NOT NULL REFERENCES review_runs (id) ON DELETE CASCADE,
    finding_id    text NOT NULL,
    file          text NOT NULL,
    line_start    integer NOT NULL,
    line_end      integer NOT NULL,
    category      text NOT NULL,
    severity      text NOT NULL,
    confidence    real NOT NULL,
    explanation   text NOT NULL,
    suggested_fix text,
    source_tool   text,
    PRIMARY KEY (run_id, finding_id)
);

CREATE TABLE IF NOT EXISTS code_chunks (
    id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    repo         text NOT NULL,  -- index key: the repo's absolute path, or "owner/name"
    path         text NOT NULL,
    symbol       text NOT NULL,
    kind         text NOT NULL,
    start_line   integer NOT NULL,
    end_line     integer NOT NULL,
    content      text NOT NULL,
    content_hash text NOT NULL,
    model        text NOT NULL,
    embedding    vector({EMBEDDING_DIM}) NOT NULL,
    indexed_at   timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS code_chunks_repo ON code_chunks (repo);
CREATE INDEX IF NOT EXISTS code_chunks_hash ON code_chunks (model, content_hash);

CREATE TABLE IF NOT EXISTS patches (
    run_id            bigint NOT NULL,
    finding_id        text NOT NULL,
    diff              text NOT NULL,
    attempts          integer NOT NULL,
    status            text NOT NULL,
    analyzers_checked boolean NOT NULL,
    PRIMARY KEY (run_id, finding_id),
    FOREIGN KEY (run_id, finding_id) REFERENCES findings (run_id, finding_id) ON DELETE CASCADE
);
"""

Source = Literal["cli", "pr", "mcp"]


class RunRecord(BaseModel):
    """What we store about one review run besides its findings and patches."""

    source: Source
    target: str  # repo path, diff file, or "owner/name#N"
    head_sha: str | None = None  # PR reviews only
    model: str | None  # None: the default model (REVIEW_MODEL_DEV)
    fix: bool
    duration_ms: int = Field(ge=0)


def elapsed_ms(started: float) -> int:
    """Milliseconds since ``started`` (a time.monotonic() value)."""
    return max(0, round((time.monotonic() - started) * 1000))


def database_url() -> str | None:
    """DATABASE_URL from the environment or .env; None means storage is off."""
    load_dotenv()
    return os.environ.get(DATABASE_URL_ENV) or None


def connect(url: str) -> psycopg.Connection[tuple[object, ...]]:
    """Open a connection and make sure the tables exist."""
    conn = psycopg.connect(url, connect_timeout=CONNECT_TIMEOUT_S)
    try:
        with conn.transaction():
            conn.execute(SCHEMA)
    except psycopg.Error:
        conn.close()
        raise
    return conn


def _model_name(model: str | None) -> str:
    """The model actually used: the one given, else the default from REVIEW_MODEL_DEV."""
    return model or os.environ.get(DEFAULT_MODEL_ENV) or "unknown"


def save_run(
    conn: psycopg.Connection[tuple[object, ...]], run: RunRecord, report: ReviewReport
) -> int:
    """Insert the run, its findings and its patches in one transaction; return the run id."""
    with conn.transaction():
        row = conn.execute(
            "INSERT INTO review_runs (source, target, head_sha, model, fix, duration_ms)"
            " VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
            (
                run.source,
                run.target,
                run.head_sha,
                _model_name(run.model),
                run.fix,
                run.duration_ms,
            ),
        ).fetchone()
        run_id = row[0] if row is not None else None
        assert isinstance(run_id, int)
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO findings (run_id, finding_id, file, line_start, line_end, category,"
                " severity, confidence, explanation, suggested_fix, source_tool)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                [
                    (run_id, f.id, f.file, f.line_start, f.line_end, f.category, f.severity,
                     f.confidence, f.explanation, f.suggested_fix, f.source_tool)
                    for f in report.findings
                ],
            )  # fmt: skip
            cur.executemany(
                "INSERT INTO patches (run_id, finding_id, diff, attempts, status,"
                " analyzers_checked) VALUES (%s, %s, %s, %s, %s, %s)",
                [
                    (run_id, p.finding_id, p.diff, p.attempts, p.status, p.analyzers_checked)
                    for p in report.patches
                ],
            )
    return run_id


def record_run(run: RunRecord, report: ReviewReport) -> int | None:
    """Save the run if DATABASE_URL is set. Returns the run id, or None if not saved.

    Never raises for a database problem: storage is a side effect, not part of the review.
    """
    url = database_url()
    if url is None:
        return None
    try:
        with connect(url) as conn:
            run_id = save_run(conn, run, report)
    except psycopg.Error as e:
        # psycopg messages name the host and user, never the password.
        logger.warning("Review not saved to the database: %s: %s", type(e).__name__, e)
        return None
    logger.info("Saved review run %d (%d finding(s))", run_id, len(report.findings))
    return run_id
