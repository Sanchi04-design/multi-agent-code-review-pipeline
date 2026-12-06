from pathlib import Path

import pytest

from app import downloads


@pytest.fixture
def base(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = (tmp_path / "files").resolve()
    folder.mkdir()
    (folder / "report.txt").write_bytes(b"report")
    (tmp_path / "secret.txt").write_bytes(b"secret")
    monkeypatch.setattr(downloads, "BASE_DIR", folder)
    return folder


def test_reads_a_file(base: Path) -> None:
    assert downloads.open_download("report.txt") == b"report"


def test_refuses_to_leave_the_folder(base: Path) -> None:
    with pytest.raises(PermissionError):
        downloads.open_download("../secret.txt")
