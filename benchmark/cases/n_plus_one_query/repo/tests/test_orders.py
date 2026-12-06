import sqlite3

import pytest

from app.orders import order_totals


@pytest.fixture
def conn() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT)")
    conn.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, amount REAL)")
    conn.executemany("INSERT INTO customers (id, name) VALUES (?, ?)",
                     [(1, "ann"), (2, "bob"), (3, "cy")])
    conn.executemany("INSERT INTO orders (customer_id, amount) VALUES (?, ?)",
                     [(1, 10.0), (1, 5.5), (2, 7.0)])
    return conn


def test_totals_per_customer(conn: sqlite3.Connection) -> None:
    assert order_totals(conn) == {"ann": 15.5, "bob": 7.0}
