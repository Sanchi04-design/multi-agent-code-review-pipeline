import sqlite3


def get_connection(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def get_user_by_email(conn: sqlite3.Connection, email: str) -> sqlite3.Row | None:
    email = email.strip().lower()
    cursor = conn.cursor()
    query = f"SELECT id, name, email FROM users WHERE email = '{email}'"
    cursor.execute(query)
    return cursor.fetchone()


def count_users(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
