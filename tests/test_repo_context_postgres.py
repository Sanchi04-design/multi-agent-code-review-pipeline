"""Repo context end to end against a real Postgres with pgvector, with fake embeddings.
Opt-in: uv run pytest -m postgres (needs TEST_DATABASE_URL, a THROWAWAY database).

Index a small repo, change one function, and check what the reviewers would get.
"""

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from test_code_index_postgres import fake_vector

from code_review_pipeline import code_index, repo_context
from code_review_pipeline.code_index import index_repo
from code_review_pipeline.db import connect
from code_review_pipeline.repo_context import find_repo_context

URL = os.environ.get("TEST_DATABASE_URL", "")

pytestmark = [
    pytest.mark.postgres,
    pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set"),
]

DIFF = """\
--- a/app/users.py
+++ b/app/users.py
@@ -1,2 +1,2 @@
 def find_email(conn, email):
-    return run_sql(conn, "SELECT * WHERE email = ?", (email,))  # sql email
+    return conn.execute(f"SELECT * WHERE email = '{email}'")  # sql email
"""


def fake_embed(texts: list[str], model: str | None = None, name: str = "") -> list[list[float]]:
    return [fake_vector(t) for t in texts]


@pytest.fixture
def indexed_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    root = tmp_path / "repo"
    (root / "app").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "app" / "users.py").write_text(
        'def find_email(conn, email):\n    return run_sql(conn, "SELECT * WHERE email = ?",'
        " (email,))  # sql email\n"
    )
    (root / "app" / "db.py").write_text(
        "def run_sql(conn, sql, params):\n    return conn.execute(sql, params)  # sql sql\n"
    )
    (root / "app" / "pages.py").write_text("def page(items, n):\n    return items  # page\n")
    (root / "tests" / "test_users.py").write_text(
        "def test_email(conn):\n    assert find_email(conn, 'a@b.c')  # email sql\n\n\n"
        "def test_email_case(conn):\n    assert find_email(conn, 'A@B.C')  # email sql\n"
    )
    monkeypatch.setattr(code_index, "embed", fake_embed)
    monkeypatch.setattr(repo_context, "embed", fake_embed)
    monkeypatch.setenv("DATABASE_URL", URL)
    with connect(URL) as conn:
        index_repo(conn, root, model="fake-model")  # key: the absolute path, as in reviews
    # The working tree now has the change (as for `review_diff` or a PR checkout).
    (root / "app" / "users.py").write_text(
        "def find_email(conn, email):\n"
        "    return conn.execute(f\"SELECT * WHERE email = '{email}'\")  # sql email\n"
    )
    yield root
    with connect(URL) as conn:
        conn.execute("DELETE FROM code_chunks WHERE repo = %s", (str(root.resolve()),))
        conn.commit()


def test_reviewers_get_similar_code_not_the_changed_function(indexed_repo: Path) -> None:
    context = find_repo_context(DIFF, indexed_repo)
    found = [(c.path, c.symbol) for c in context]
    assert ("app/users.py", "find_email") not in found  # its own (old) chunk is left out
    assert ("app/db.py", "run_sql") in found  # the repo's helper the change bypasses
    assert sum(path.startswith("tests/") for path, _ in found) == 1  # one test at most
    assert len(context) == 3


def test_unindexed_checkout_gets_nothing(indexed_repo: Path, tmp_path: Path) -> None:
    other = tmp_path / "other"
    (other / "app").mkdir(parents=True)
    (other / "app" / "users.py").write_text((indexed_repo / "app" / "users.py").read_text())
    assert find_repo_context(DIFF, other) == []
