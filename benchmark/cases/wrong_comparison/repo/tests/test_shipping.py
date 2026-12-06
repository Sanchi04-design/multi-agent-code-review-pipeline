from app.shipping import shipping_cost


def test_small_order_pays() -> None:
    assert shipping_cost(20.0) == 4.99


def test_free_from_fifty() -> None:
    assert shipping_cost(50.0) == 0.0
    assert shipping_cost(80.0) == 0.0


def test_express_adds_ten() -> None:
    assert shipping_cost(20.0, express=True) == 14.99
