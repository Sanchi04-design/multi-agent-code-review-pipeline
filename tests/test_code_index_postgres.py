"""The code index against a real Postgres with pgvector. Opt-in: uv run pytest -m postgres

Embeddings are a fake (no model calls): each chunk gets a vector from its code, so the
search results are predictable. Needs TEST_DATABASE_URL pointing at a THROWAWAY database.
"""

import os
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest

from code_review_pipeline import code_index
from code_review_pipeline.code_index import index_repo, search_similar
from code_review_pipeline.db import connect
from code_review_pipeline.gateway import EMBEDDING_DIM

URL = os.environ.get("TEST_DATABASE_URL", "")

pytestmark = [
    pytest.mark.postgres,
    pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set"),
]

TOPICS = ["sql", "page", "email"]


def fake_vector(text: str) -> list[float]:
    """One dimension per topic word in the text, so 'similar' code is predictable."""
    v = [0.0] * EMBEDDING_DIM
    for i, topic in enumerate(TOPICS):
        v[i] = float(text.count(topic))
    v[-1] = 0.01  # never the zero vector
    return v


@pytest.fixture
def embedded(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace the embedding model; records every text sent to it."""
    sent: list[str] = []

    def fake_embed(texts: list[str], model: str | None = None, name: str = "") -> list[list[float]]:
        sent.extend(texts)
        return [fake_vector(t) for t in texts]

    monkeypatch.setattr(code_index, "embed", fake_embed)
    return sent


@pytest.fixture
def conn() -> Iterator[psycopg.Connection[tuple[object, ...]]]:
    with connect(URL) as conn, conn.transaction(force_rollback=True):
        yield conn


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "app").mkdir(parents=True)
    (root / "app" / "db.py").write_text(
        "def run_sql(conn, sql, params):\n    return conn.execute(sql, params)  # sql sql\n\n\n"
        "def find_email(conn, email):\n    return run_sql(conn, 'email', (email,))  # email\n"
    )
    (root / "app" / "pages.py").write_text(
        "def page(items, n):\n    return items[n * 10 : (n + 1) * 10]  # page page\n"
    )
    return root


def test_index_then_search(conn, embedded: list[str], repo: Path) -> None:
    stats = index_repo(conn, repo, "test/repo", model="fake-model")
    assert (stats.files, stats.chunks, stats.embedded, stats.reused) == (2, 3, 3, 0)
    [best, *_] = search_similar(conn, "test/repo", fake_vector("sql sql sql"), k=3)
    assert (best.path, best.symbol, best.start_line, best.end_line) == (
        "app/db.py",
        "run_sql",
        1,
        2,
    )
    assert "conn.execute(sql, params)" in best.text
    assert best.distance < 0.1
    pages = search_similar(conn, "test/repo", fake_vector("page"), k=1)
    assert [c.symbol for c in pages] == ["page"]


def test_reindex_embeds_only_changed_code(conn, embedded: list[str], repo: Path) -> None:
    index_repo(conn, repo, "test/repo", model="fake-model")
    embedded.clear()
    (repo / "app" / "pages.py").write_text(
        "\n\ndef page(items, n, size=10):\n    return items[n * size : (n + 1) * size]  # page\n"
    )
    stats = index_repo(conn, repo, "test/repo", model="fake-model")
    assert (stats.embedded, stats.reused) == (1, 2)
    assert len(embedded) == 1 and "size=10" in embedded[0]
    [page] = search_similar(conn, "test/repo", fake_vector("page"), k=1)
    assert (page.start_line, page.end_line) == (3, 4)  # stored lines follow the new code


def test_deleted_code_leaves_the_index(conn, embedded: list[str], repo: Path) -> None:
    index_repo(conn, repo, "test/repo", model="fake-model")
    (repo / "app" / "pages.py").unlink()
    stats = index_repo(conn, repo, "test/repo", model="fake-model")
    assert stats.chunks == 2
    found = search_similar(conn, "test/repo", fake_vector("page"), k=5)
    assert "page" not in {c.symbol for c in found}


def test_repos_are_kept_apart(conn, embedded: list[str], repo: Path) -> None:
    index_repo(conn, repo, "test/one", model="fake-model")
    assert search_similar(conn, "test/other", fake_vector("sql"), k=3) == []


def test_another_model_gets_its_own_embeddings(conn, embedded: list[str], repo: Path) -> None:
    index_repo(conn, repo, "test/repo", model="fake-model")
    stats = index_repo(conn, repo, "test/repo", model="other-model")
    assert stats.embedded == 3  # vectors from different models can't be mixed
