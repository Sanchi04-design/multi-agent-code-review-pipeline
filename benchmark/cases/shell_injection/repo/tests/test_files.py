from pathlib import Path

from app.files import line_count


def test_counts_lines(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("a\nb\nc\n")
    assert line_count(str(path)) == 3


def test_path_with_spaces(tmp_path: Path) -> None:
    path = tmp_path / "my notes.txt"
    path.write_text("a\nb\n")
    assert line_count(str(path)) == 2
