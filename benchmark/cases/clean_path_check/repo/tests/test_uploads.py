from pathlib import Path

import pytest

from app import uploads


@pytest.fixture
def upload_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = (tmp_path / "uploads").resolve()
    folder.mkdir()
    (folder / "report.txt").write_bytes(b"hello")
    monkeypatch.setattr(uploads, "UPLOAD_DIR", folder)
    return folder


def test_reads_an_upload(upload_dir: Path) -> None:
    assert uploads.read_upload("report.txt") == b"hello"


def test_refuses_paths_outside_the_upload_dir(upload_dir: Path) -> None:
    (upload_dir.parent / "secret.txt").write_bytes(b"secret")
    with pytest.raises(PermissionError):
        uploads.read_upload("../secret.txt")
