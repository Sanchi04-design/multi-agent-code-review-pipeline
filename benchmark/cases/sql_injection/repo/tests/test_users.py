import sqlite3

import pytest
from app.users import count_users, get_connection, get_user_by_email


@pytest.fixture
def conn() -> sqlite3.Connection:
    conn = get_connection(":memory:")
    conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, email TEXT)")
    conn.executemany(
        "INSERT INTO users (name, email) VALUES (?, ?)",
        [("Alice", "alice@example.com"), ("Liam", "o'brien@example.com")],
    )
    return conn


def test_lookup_ignores_case_and_spaces(conn: sqlite3.Connection) -> None:
    user = get_user_by_email(conn, "  Alice@Example.com ")
    assert user is not None and user["name"] == "Alice"


def test_unknown_email_returns_none(conn: sqlite3.Connection) -> None:
    assert get_user_by_email(conn, "nobody@example.com") is None


def test_email_with_a_quote_is_found(conn: sqlite3.Connection) -> None:
    user = get_user_by_email(conn, "o'brien@example.com")
    assert user is not None and user["name"] == "Liam"


def test_sql_in_the_email_is_not_executed(conn: sqlite3.Connection) -> None:
    assert get_user_by_email(conn, "nobody' OR '1'='1") is None


def test_count_users(conn: sqlite3.Connection) -> None:
    assert count_users(conn) == 2
