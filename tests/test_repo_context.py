"""Tests for repo context (repo RAG) with no database and no model: finding the changed
functions, picking chunks, and staying out of the way whenever anything is missing."""

import logging
from pathlib import Path
from typing import Any

import psycopg
import pytest

from code_review_pipeline import repo_context
from code_review_pipeline.gateway import LLMResponseError
from code_review_pipeline.models import SimilarChunk
from code_review_pipeline.repo_context import (
    MAX_CHUNK_CHARS,
    changed_chunks,
    find_repo_context,
    is_test_path,
    pick,
)

APP = """\
def lookup(conn, email):
    email = email.strip()
    return conn.execute("SELECT 1 WHERE e = ?", (email,))


def untouched():
    return 1
"""

# Line 2 of lookup changes; untouched() does not.
DIFF = """\
--- a/app/users.py
+++ b/app/users.py
@@ -1,3 +1,3 @@
 def lookup(conn, email):
-    email = email.strip()
+    email = email.strip().lower()
     return conn.execute("SELECT 1 WHERE e = ?", (email,))
"""


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "users.py").write_text(APP.replace("strip()\n", "strip().lower()\n", 1))
    return tmp_path


def chunk(path: str, symbol: str, distance: float, text: str = "code") -> SimilarChunk:
    return SimilarChunk(path=path, symbol=symbol, start_line=1, end_line=2, text=text,
                        distance=distance)  # fmt: skip


@pytest.mark.parametrize(
    ("path", "expected"),
    [("tests/test_users.py", True), ("app/tests/helpers.py", True), ("test_x.py", True),
     ("app/users_test.py", True), ("conftest.py", True), ("app/users.py", False),
     ("app/testing_tools.py", False)],
)  # fmt: skip
def test_is_test_path(path: str, expected: bool) -> None:
    assert is_test_path(path) is expected


def test_changed_chunks_are_the_functions_with_added_lines(repo: Path) -> None:
    [found] = changed_chunks(DIFF, repo)
    where = (found.path, found.symbol, found.start_line, found.end_line)
    assert where == ("app/users.py", "lookup", 1, 3)
    assert ".lower()" in found.text  # the new code, read from the checkout


def test_unsafe_or_missing_paths_are_ignored(repo: Path) -> None:
    for path in ["../outside.py", "/etc/passwd.py", "app/missing.py"]:
        diff = DIFF.replace("app/users.py", path)
        assert changed_chunks(diff, repo) == []


def test_invalid_python_gives_no_chunks(repo: Path) -> None:
    (repo / "app" / "users.py").write_text("def broken(:\n")
    assert changed_chunks(DIFF, repo) == []


def test_pick_skips_excluded_duplicates_and_extra_tests() -> None:
    candidates = [
        chunk("app/users.py", "lookup", 0.0),  # the changed function's own old chunk
        chunk("tests/test_users.py", "test_a", 0.1),
        chunk("tests/test_users.py", "test_b", 0.15),  # a second test: over the cap
        chunk("app/db.py", "run_sql", 0.2),
        chunk("app/db.py", "run_sql", 0.2),  # the same chunk found by another query
        chunk("app/pages.py", "page", 0.3),
        chunk("app/far.py", "far", 0.9),
    ]
    got = pick(candidates, exclude={("app/users.py", "lookup")})
    assert [(c.path, c.symbol) for c in got] == [
        ("tests/test_users.py", "test_a"), ("app/db.py", "run_sql"), ("app/pages.py", "page")
    ]  # fmt: skip


def test_pick_cuts_long_chunks() -> None:
    [got] = pick([chunk("app/a.py", "f", 0.1, text="x" * (MAX_CHUNK_CHARS * 2))], exclude=set())
    assert len(got.text) == MAX_CHUNK_CHARS


# --- find_repo_context: optional by design --------------------------------------------------


class FakeConn:
    def __enter__(self) -> "FakeConn":
        return self

    def __exit__(self, *exc: object) -> None:
        pass


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """DATABASE_URL set; connect, the index and the embedding model are fakes."""
    log: dict[str, Any] = {"model": "gemini/emb", "embedded": [], "searched": []}
    monkeypatch.setenv("DATABASE_URL", "postgresql://example")
    monkeypatch.setattr(repo_context, "connect", lambda url: FakeConn())
    monkeypatch.setattr(repo_context, "indexed_model", lambda conn, key: log["model"])

    def fake_embed(texts: list[str], model: str | None = None, name: str = "") -> list[list[float]]:
        log["embedded"].append((texts, model))
        return [[1.0] for _ in texts]

    def fake_search(conn: Any, key: str, vector: list[float], k: int) -> list[SimilarChunk]:
        log["searched"].append(key)
        return [chunk("app/users.py", "lookup", 0.0), chunk("app/db.py", "run_sql", 0.2)]

    monkeypatch.setattr(repo_context, "embed", fake_embed)
    monkeypatch.setattr(repo_context, "search_similar", fake_search)
    return log


def test_finds_similar_code_for_the_changed_function(fakes, repo: Path) -> None:
    got = find_repo_context(DIFF, repo)
    assert [(c.path, c.symbol) for c in got] == [("app/db.py", "run_sql")]  # not itself
    [(texts, model)] = fakes["embedded"]
    assert model == "gemini/emb"  # the model the repo was indexed with
    assert texts[0].startswith("# app/users.py: lookup\n")
    assert fakes["searched"] == [str(repo.resolve())]  # index key: the checkout's path


def test_no_database_url_means_no_context(fakes, repo: Path, monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "")
    assert find_repo_context(DIFF, repo) == []
    assert fakes["embedded"] == []


def test_no_checkout_means_no_context(fakes) -> None:
    assert find_repo_context(DIFF, None) == []


def test_no_changed_function_means_no_lookup(fakes, repo: Path) -> None:
    assert find_repo_context(DIFF.replace("app/users.py", "app/other.py"), repo) == []
    assert fakes["embedded"] == []


def test_unindexed_repo_costs_no_embedding(fakes, repo: Path) -> None:
    fakes["model"] = None
    assert find_repo_context(DIFF, repo) == []
    assert fakes["embedded"] == []


@pytest.mark.parametrize(
    "error", [psycopg.OperationalError("db down"), LLMResponseError("bad embedding")]
)
def test_errors_mean_no_context_not_a_failed_review(
    fakes, repo: Path, monkeypatch, caplog, error: Exception
) -> None:
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise error

    monkeypatch.setattr(repo_context, "embed", broken)
    with caplog.at_level(logging.WARNING):
        assert find_repo_context(DIFF, repo) == []
    assert "Reviewing without repo context" in caplog.text
