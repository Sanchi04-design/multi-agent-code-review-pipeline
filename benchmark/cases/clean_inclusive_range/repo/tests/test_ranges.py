from app.ranges import in_range


def test_inside() -> None:
    assert in_range(5, 1, 10)


def test_low_is_included() -> None:
    assert in_range(1, 1, 10)


def test_high_is_included() -> None:
    assert in_range(10, 1, 10)


def test_outside() -> None:
    assert not in_range(11, 1, 10)
    assert not in_range(0, 1, 10)
