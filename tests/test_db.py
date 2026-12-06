"""Tests for db.py without a database: storage is opt-in and never breaks a review.

The real SQL is tested against Postgres in test_db_postgres.py (opt-in).
"""

import logging

import psycopg
import pytest

from code_review_pipeline import db
from code_review_pipeline.db import RunRecord, elapsed_ms, record_run
from code_review_pipeline.models import Finding, ReviewReport

RUN = RunRecord(source="cli", target="change.diff", model="gemini/m", fix=False, duration_ms=5)
REPORT = ReviewReport(
    findings=[
        Finding(
            file="a.py", line_start=1, line_end=1, category="logic", severity="low",
            confidence=0.9, explanation="Example.",
        )
    ]
)  # fmt: skip


def test_without_database_url_nothing_is_saved(monkeypatch: pytest.MonkeyPatch) -> None:
    def must_not_connect(url: str) -> None:
        raise AssertionError("connected without DATABASE_URL")

    monkeypatch.setattr(db, "connect", must_not_connect)
    assert record_run(RUN, REPORT) is None  # conftest sets DATABASE_URL to ""


def test_database_error_is_logged_not_raised(monkeypatch: pytest.MonkeyPatch, caplog) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://crp:s3cret@db.invalid/crp")

    def refused(url: str) -> None:
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(db, "connect", refused)
    with caplog.at_level(logging.WARNING):
        assert record_run(RUN, REPORT) is None
    assert "not saved" in caplog.text
    assert "s3cret" not in caplog.text  # the URL (with its password) is never logged


def test_saved_run_returns_its_id(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://example")
    saved: list[tuple[RunRecord, ReviewReport]] = []

    class FakeConn:
        def __enter__(self) -> "FakeConn":
            return self

        def __exit__(self, *exc: object) -> None:
            pass

    def fake_save(conn: object, run: RunRecord, report: ReviewReport) -> int:
        saved.append((run, report))
        return 42

    monkeypatch.setattr(db, "connect", lambda url: FakeConn())
    monkeypatch.setattr(db, "save_run", fake_save)
    assert record_run(RUN, REPORT) == 42
    assert saved == [(RUN, REPORT)]


def test_model_name_falls_back_to_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REVIEW_MODEL_DEV", "gemini/default")
    assert db._model_name("gemini/given") == "gemini/given"
    assert db._model_name(None) == "gemini/default"
    monkeypatch.setenv("REVIEW_MODEL_DEV", "")
    assert db._model_name(None) == "unknown"


def test_elapsed_ms(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(db.time, "monotonic", lambda: 12.5)
    assert elapsed_ms(10.0) == 2500
