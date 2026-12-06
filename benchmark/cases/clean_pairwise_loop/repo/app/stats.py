def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def increasing_steps(values: list[float]) -> int:
    """Count how many values are larger than the value just before them."""
    count = 0
    for i in range(len(values) - 1):
        if values[i + 1] > values[i]:
            count += 1
    return count
