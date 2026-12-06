from app.validation import all_valid_emails


def test_all_valid() -> None:
    assert all_valid_emails(["a@b.co", "x.y@mail.example.org"])


def test_one_bad_address_fails() -> None:
    assert not all_valid_emails(["a@b.co", "no-at-sign.com"])


def test_first_bad_address_fails() -> None:
    assert not all_valid_emails(["@b.co"])


def test_empty_list_is_valid() -> None:
    assert all_valid_emails([])
