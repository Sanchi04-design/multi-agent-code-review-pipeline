def in_range(value: int, low: int, high: int) -> bool:
    """True if low <= value <= high (both ends included, as the public API docs say)."""
    return low <= value <= high
