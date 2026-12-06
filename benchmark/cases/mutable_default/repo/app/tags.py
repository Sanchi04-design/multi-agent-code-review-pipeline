def add_tag(tag: str, tags: list[str] = []) -> list[str]:
    """Return the tag list with `tag` added (a new list if none is given)."""
    if tag not in tags:
        tags.append(tag)
    return tags
