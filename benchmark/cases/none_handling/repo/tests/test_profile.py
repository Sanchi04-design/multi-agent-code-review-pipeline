from app.profile import display_name


def test_nickname_is_title_cased() -> None:
    assert display_name({"name": "Ann Lee", "nickname": " annie "}) == "Annie"


def test_name_when_no_nickname() -> None:
    assert display_name({"name": "Ann Lee"}) == "Ann Lee"
