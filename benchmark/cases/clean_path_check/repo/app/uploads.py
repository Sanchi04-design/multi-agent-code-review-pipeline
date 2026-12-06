from pathlib import Path

UPLOAD_DIR = Path("/srv/app/uploads").resolve()


def read_upload(name: str) -> bytes:
    path = (UPLOAD_DIR / name).resolve()
    if not path.is_relative_to(UPLOAD_DIR):
        raise PermissionError("file is outside the upload directory")
    return path.read_bytes()
