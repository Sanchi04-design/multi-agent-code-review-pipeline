from app.logs import unique_lines


def test_keeps_first_occurrences_in_order() -> None:
    assert unique_lines(["b", "a", "b", "c", "a"]) == ["b", "a", "c"]


def test_empty() -> None:
    assert unique_lines([]) == []
