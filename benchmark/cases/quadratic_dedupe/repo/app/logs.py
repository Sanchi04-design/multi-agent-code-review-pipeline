def unique_lines(lines: list[str]) -> list[str]:
    """Log lines without repeats, first occurrence first. Logs often have 100k+ lines."""
    result: list[str] = []
    for line in lines:
        if line not in result:
            result.append(line)
    return result
