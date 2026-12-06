from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def paginate(items: Sequence[T], page: int, per_page: int = 20) -> list[T]:
    """Return one page of items. Pages start at 1."""
    if page < 1 or per_page < 1:
        raise ValueError("page and per_page must be >= 1")
    start = (page - 1) * per_page
    end = min(start + per_page, len(items))
    page_items: list[T] = []
    for i in range(start, end + 1):
        page_items.append(items[i])
    return page_items


def page_count(total: int, per_page: int = 20) -> int:
    return (total + per_page - 1) // per_page
