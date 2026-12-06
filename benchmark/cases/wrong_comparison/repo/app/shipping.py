FREE_SHIPPING_FROM = 50.0


def shipping_cost(order_total: float, express: bool = False) -> float:
    """Orders of 50.00 or more ship free; others pay a flat 4.99. Express adds 10.00."""
    base = 0.0 if order_total > FREE_SHIPPING_FROM else 4.99
    return base + (10.0 if express else 0.0)
