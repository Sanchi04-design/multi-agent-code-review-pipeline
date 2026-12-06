from app.stats import increasing_steps, mean


def test_mean() -> None:
    assert mean([1.0, 2.0, 3.0]) == 2.0


def test_increasing_steps() -> None:
    assert increasing_steps([1, 2, 2, 3, 1, 5]) == 3


def test_short_lists_have_no_steps() -> None:
    assert increasing_steps([]) == 0
    assert increasing_steps([4]) == 0
