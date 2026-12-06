"""Tests for the code index without a database or a model: chunking and file discovery.

Indexing and search against real Postgres are in test_code_index_postgres.py (opt-in).
"""

import os
from pathlib import Path

import pytest

from code_review_pipeline import code_index
from code_review_pipeline.code_index import (
    MAX_EMBED_CHARS,
    CodeChunk,
    chunk_repo,
    chunk_source,
    repo_python_files,
    vector_literal,
)

SOURCE = '''\
"""Module docstring."""
import functools

LIMIT = 10


def plain(a):
    def helper():
        return a
    return helper()


@functools.cache
async def fetch(url):
    return url


class Repo:
    """Has methods."""

    def __init__(self, conn):
        self.conn = conn

    @property
    def size(self):
        return 1


class Empty(Exception):
    pass
'''


def test_chunks_are_functions_methods_and_method_less_classes() -> None:
    chunks = chunk_source("app/repo.py", SOURCE)
    got = [(c.symbol, c.kind, c.start_line, c.end_line) for c in chunks]
    assert got == [
        ("plain", "function", 7, 10),  # the nested helper stays inside its parent
        ("fetch", "function", 13, 15),  # starts at the decorator
        ("Repo.__init__", "method", 21, 22),
        ("Repo.size", "method", 24, 26),
        ("Empty", "class", 29, 30),
    ]
    assert chunks[0].text.startswith("def plain(a):") and "return helper()" in chunks[0].text
    assert chunks[1].text.startswith("@functools.cache")
    assert all(c.path == "app/repo.py" for c in chunks)


def test_module_level_code_is_not_a_chunk() -> None:
    assert chunk_source("m.py", "x = 1\nprint(x)\n") == []


def test_invalid_python_raises_syntax_error() -> None:
    with pytest.raises(SyntaxError):
        chunk_source("bad.py", "def broken(:\n")


def test_hash_depends_on_path_symbol_and_code() -> None:
    a = CodeChunk(path="a.py", symbol="f", kind="function", start_line=1, end_line=2,
                  text="def f():\n    return 1")  # fmt: skip
    moved = a.model_copy(update={"start_line": 40, "end_line": 41})
    changed = a.model_copy(update={"text": "def f():\n    return 2"})
    assert a.content_hash == moved.content_hash  # line numbers alone don't need a new embedding
    assert a.content_hash != changed.content_hash
    assert a.embed_text.startswith("# a.py: f\n")


def test_embed_text_is_cut_to_the_limit() -> None:
    big = CodeChunk(path="a.py", symbol="f", kind="function", start_line=1, end_line=1,
                    text="x" * (MAX_EMBED_CHARS * 2))  # fmt: skip
    assert len(big.embed_text) == MAX_EMBED_CHARS


def test_vector_literal() -> None:
    assert vector_literal([0.5, -1, 2.25]) == "[0.5,-1.0,2.25]"


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    paths = ["app/a.py", "app/b.py", "tests/test_a.py", ".venv/lib/x.py", "venv/y.py",
             "node_modules/z.py", ".hidden/h.py", "app/__pycache__/c.py"]  # fmt: skip
    for path in paths:
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text("def f():\n    return 1\n")
    (root / "README.md").write_text("not python")
    (root / "app" / "big.py").write_text("x = 1\n" * 50_000)  # over MAX_FILE_BYTES
    (root / "app" / "bad.py").write_text("def broken(:\n")
    outside = tmp_path / "secret.py"
    outside.write_text("def secret():\n    return 'outside the repo'\n")
    os.symlink(outside, root / "app" / "link.py")
    return root


def test_finds_repo_python_files_only(repo: Path) -> None:
    assert repo_python_files(repo) == ["app/a.py", "app/b.py", "app/bad.py", "tests/test_a.py"]


def test_stops_at_max_files(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(code_index, "MAX_FILES", 2)
    assert repo_python_files(repo) == ["app/a.py", "app/b.py"]


def test_chunk_repo_skips_invalid_files(repo: Path) -> None:
    chunks, files, skipped = chunk_repo(repo)
    assert (files, skipped) == (4, 1)  # bad.py is not valid Python
    assert sorted(c.path for c in chunks) == ["app/a.py", "app/b.py", "tests/test_a.py"]
