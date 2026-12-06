import sqlite3

import pytest

from app.user_list import list_users


@pytest.fixture
def conn() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, created_at TEXT)")
    conn.executemany(
        "INSERT INTO users (name, created_at) VALUES (?, ?)",
        [("Cara", "2026-01-01"), ("Abe", "2026-03-01"), ("Bo", "2026-02-01")],
    )
    return conn


def test_sorted_by_name(conn: sqlite3.Connection) -> None:
    assert [r["name"] for r in list_users(conn)] == ["Abe", "Bo", "Cara"]


def test_limit(conn: sqlite3.Connection) -> None:
    assert len(list_users(conn, limit=2)) == 2


def test_sorted_by_created_at(conn: sqlite3.Connection) -> None:
    assert [r["name"] for r in list_users(conn, sort_by="created_at")] == ["Cara", "Bo", "Abe"]


def test_unknown_column_is_rejected(conn: sqlite3.Connection) -> None:
    with pytest.raises(ValueError):
        list_users(conn, sort_by="name; DROP TABLE users")
