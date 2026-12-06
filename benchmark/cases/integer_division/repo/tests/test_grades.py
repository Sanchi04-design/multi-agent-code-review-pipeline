from app.grades import average


def test_empty() -> None:
    assert average([]) == 0.0


def test_whole_number() -> None:
    assert average([2, 4]) == 3.0


def test_fraction_is_kept_and_rounded() -> None:
    assert average([1, 2]) == 1.5
    assert average([1, 1, 2]) == 1.33
