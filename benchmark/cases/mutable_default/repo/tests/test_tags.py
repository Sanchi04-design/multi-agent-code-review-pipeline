from app.tags import add_tag


def test_adds_to_a_given_list() -> None:
    assert add_tag("b", ["a"]) == ["a", "b"]


def test_no_duplicates() -> None:
    assert add_tag("a", ["a"]) == ["a"]


def test_each_call_without_a_list_starts_empty() -> None:
    assert add_tag("x") == ["x"]
    assert add_tag("y") == ["y"]
