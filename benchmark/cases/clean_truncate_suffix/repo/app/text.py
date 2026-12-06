def truncate(text: str, limit: int, suffix: str = "") -> str:
    """Shorten text to at most `limit` characters, ending with `suffix` when it is cut."""
    if len(text) <= limit:
        return text
    if limit <= len(suffix):
        return text[:limit]
    return text[: limit - len(suffix)] + suffix


def word_count(text: str) -> int:
    return len(text.split())
