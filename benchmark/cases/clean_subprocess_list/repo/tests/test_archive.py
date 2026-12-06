import tarfile
from pathlib import Path

from app.archive import make_archive


def names(archive: Path) -> set[str]:
    with tarfile.open(archive) as tar:
        return {Path(n).name for n in tar.getnames()}


def test_archives_the_folder(tmp_path: Path) -> None:
    folder = tmp_path / "data"
    folder.mkdir()
    (folder / "a.txt").write_text("a")
    make_archive(str(folder), str(tmp_path / "out.tar.gz"))
    assert "a.txt" in names(tmp_path / "out.tar.gz")


def test_exclude_patterns(tmp_path: Path) -> None:
    folder = tmp_path / "data"
    folder.mkdir()
    (folder / "a.txt").write_text("a")
    (folder / "b.log").write_text("b")
    make_archive(str(folder), str(tmp_path / "out.tar.gz"), exclude=["*.log", "x; rm -rf ~"])
    assert names(tmp_path / "out.tar.gz") >= {"a.txt"}
    assert "b.log" not in names(tmp_path / "out.tar.gz")
