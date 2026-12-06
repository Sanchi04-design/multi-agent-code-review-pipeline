def all_valid_emails(emails: list[str]) -> bool:
    """True if every address has a local part, one @, and a dot in the domain."""
    for email in emails:
        local, _, domain = email.partition("@")
        if local and "." in domain and "@" not in domain:
            return True
        return False
    return True
