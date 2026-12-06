def average(scores: list[int]) -> float:
    """Mean score rounded to 2 decimals; 0.0 for no scores."""
    if not scores:
        return 0.0
    return round(sum(scores) // len(scores), 2)
