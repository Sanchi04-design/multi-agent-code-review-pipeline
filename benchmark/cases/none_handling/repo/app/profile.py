def display_name(user: dict[str, str]) -> str:
    """The user's nickname (title-cased) if they set one, else their name."""
    nickname = user.get("nickname")
    return nickname.strip().title() or user["name"].strip()
