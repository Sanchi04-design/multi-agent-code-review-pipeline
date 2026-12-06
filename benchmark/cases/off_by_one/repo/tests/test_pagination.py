import pytest
from app.pagination import page_count, paginate

ITEMS = list(range(10))


def test_first_page() -> None:
    assert paginate(ITEMS, 1, 3) == [0, 1, 2]


def test_middle_page() -> None:
    assert paginate(ITEMS, 2, 3) == [3, 4, 5]


def test_last_partial_page() -> None:
    assert paginate(ITEMS, 4, 3) == [9]


def test_page_past_the_end_is_empty() -> None:
    assert paginate(ITEMS, 5, 3) == []


def test_invalid_page_is_rejected() -> None:
    with pytest.raises(ValueError):
        paginate(ITEMS, 0, 3)


def test_page_count() -> None:
    assert page_count(10, 3) == 4
