import sqlite3

SORTABLE_COLUMNS = {"name", "created_at"}


def list_users(
    conn: sqlite3.Connection, limit: int = 50, sort_by: str = "name"
) -> list[sqlite3.Row]:
    if sort_by not in SORTABLE_COLUMNS:
        raise ValueError(f"cannot sort by {sort_by!r}")
    return conn.execute(
        f"SELECT id, name, created_at FROM users ORDER BY {sort_by} LIMIT ?", (limit,)
    ).fetchall()
