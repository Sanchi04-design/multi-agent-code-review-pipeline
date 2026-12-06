from pathlib import Path

BASE_DIR = Path("/srv/files").resolve()


def open_download(name: str) -> bytes:
    """The bytes of a file in the download folder."""
    path = BASE_DIR / name
    return path.read_bytes()
