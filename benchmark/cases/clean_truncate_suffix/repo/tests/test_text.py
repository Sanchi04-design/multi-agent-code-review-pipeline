from app.text import truncate, word_count


def test_short_text_is_unchanged() -> None:
    assert truncate("hello", 10) == "hello"
    assert truncate("hello", 10, suffix="...") == "hello"


def test_cut_without_suffix() -> None:
    assert truncate("hello world", 5) == "hello"


def test_cut_with_suffix_fits_the_limit() -> None:
    assert truncate("hello world", 8, suffix="...") == "hello..."
    assert len(truncate("hello world", 8, suffix="...")) == 8


def test_limit_shorter_than_suffix() -> None:
    assert truncate("hello world", 2, suffix="...") == "he"


def test_word_count() -> None:
    assert word_count("a b  c") == 3
