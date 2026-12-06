import sqlite3


def order_totals(conn: sqlite3.Connection) -> dict[str, float]:
    """Total order amount per customer, for the monthly report (thousands of customers)."""
    totals: dict[str, float] = {}
    for customer_id, name in conn.execute("SELECT id, name FROM customers").fetchall():
        amounts = conn.execute(
            "SELECT amount FROM orders WHERE customer_id = ?", (customer_id,)
        ).fetchall()
        if amounts:
            totals[name] = sum(amount for (amount,) in amounts)
    return totals
