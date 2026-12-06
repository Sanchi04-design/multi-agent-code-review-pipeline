"""Code index for repo RAG: function-level chunks of a repo, embedded and stored in pgvector.

    repo files -> ast -> one chunk per function / method (or method-less class)
               -> embedding (only for chunks not seen before) -> code_chunks table

The code under review is untrusted: ``ast.parse`` only reads it (it never runs it), files
are found without following symlinks, and big or odd files are skipped. Chunks are sent to
the embedding model, like diffs are sent to the review model.

Re-indexing is cheap: a chunk's embedding is reused when its content hash (and the model)
match a stored one, so only new or changed functions are embedded again.
"""

import ast
import hashlib
import logging
import os
from pathlib import Path
from typing import Literal

import psycopg
from pydantic import BaseModel

from code_review_pipeline.gateway import embed, embedding_model
from code_review_pipeline.models import SimilarChunk

logger = logging.getLogger(__name__)

SKIP_DIRS = {"__pycache__", "node_modules", "venv", "env", "site-packages", "build", "dist"}
MAX_FILE_BYTES = 200_000
MAX_FILES = 2_000
MAX_EMBED_CHARS = 6_000  # the embedding model reads ~2,000 tokens; longer text is cut

ChunkKind = Literal["function", "method", "class"]


class CodeChunk(BaseModel):
    """One function, method or method-less class, as found in the repo."""

    path: str  # relative to the repo root, with "/"
    symbol: str  # "name", or "Class.method" for a method
    kind: ChunkKind
    start_line: int  # first decorator line, if any
    end_line: int
    text: str

    @property
    def embed_text(self) -> str:
        """What gets embedded: where the code is, then the code (cut to MAX_EMBED_CHARS)."""
        return f"# {self.path}: {self.symbol}\n{self.text}"[:MAX_EMBED_CHARS]

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.embed_text.encode()).hexdigest()


class IndexStats(BaseModel):
    """What one indexing run did."""

    repo: str
    files: int
    skipped_files: int  # unreadable, not valid Python, or too big
    chunks: int
    embedded: int  # new embeddings requested from the model
    reused: int  # embeddings reused from the table


def vector_literal(vector: list[float]) -> str:
    """A vector in pgvector's text form, e.g. "[0.1,0.2]"."""
    return "[" + ",".join(repr(float(x)) for x in vector) + "]"


def repo_python_files(root: Path) -> list[str]:
    """Relative paths of the repo's .py files, sorted. Skips hidden and vendored folders,
    symlinks and files over MAX_FILE_BYTES; stops at MAX_FILES."""
    found: list[str] = []
    for folder, dirs, files in os.walk(root):  # does not follow symlinked folders
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in SKIP_DIRS)
        for name in sorted(files):
            path = Path(folder) / name
            if path.suffix != ".py" or path.is_symlink():
                continue
            if path.stat().st_size > MAX_FILE_BYTES:
                continue
            found.append(path.relative_to(root).as_posix())
            if len(found) >= MAX_FILES:
                logger.warning("Indexing only the first %d Python files", MAX_FILES)
                return found
    return found


def chunk_source(path: str, source: str) -> list[CodeChunk]:
    """Chunks of one file. Raises SyntaxError/ValueError/RecursionError for invalid code."""
    tree = ast.parse(source, filename=path)
    lines = source.splitlines()
    chunks: list[CodeChunk] = []

    def add(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef, symbol: str,
            kind: ChunkKind) -> None:  # fmt: skip
        start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
        end = node.end_lineno or node.lineno
        text = "\n".join(lines[start - 1 : end])
        chunks.append(CodeChunk(path=path, symbol=symbol, kind=kind, start_line=start,
                                end_line=end, text=text))  # fmt: skip

    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            add(node, node.name, "function")
        elif isinstance(node, ast.ClassDef):
            methods = [
                n for n in node.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)
            ]
            for method in methods:
                add(method, f"{node.name}.{method.name}", "method")
            if not methods:
                add(node, node.name, "class")
    return chunks


def chunk_repo(root: Path) -> tuple[list[CodeChunk], int, int]:
    """All chunks of the repo, plus (files read, files skipped)."""
    chunks: list[CodeChunk] = []
    files = repo_python_files(root)
    skipped = 0
    for path in files:
        try:
            source = (root / path).read_text(encoding="utf-8")
            chunks += chunk_source(path, source)
        except (OSError, SyntaxError, ValueError, RecursionError) as e:
            skipped += 1
            logger.info("Not indexing %s: %s", path, type(e).__name__)
    return chunks, len(files), skipped


def index_repo(
    conn: psycopg.Connection[tuple[object, ...]],
    root: Path,
    repo_key: str | None = None,
    model: str | None = None,
) -> IndexStats:
    """(Re)build the index of the repo at ``root`` under ``repo_key`` (default: its absolute
    path). The old chunks of that repo are replaced in one transaction."""
    root = root.resolve()
    key = repo_key or str(root)
    model = model or embedding_model()
    chunks, files, skipped = chunk_repo(root)

    # Embeddings are passed to and from Postgres as pgvector's text form "[0.1,0.2,...]".
    hashes = list({c.content_hash for c in chunks})
    rows = conn.execute(
        "SELECT DISTINCT ON (content_hash) content_hash, embedding::text FROM code_chunks"
        " WHERE model = %s AND content_hash = ANY(%s)",
        (model, hashes),
    ).fetchall()
    known = {str(h): str(v) for h, v in rows}
    missing = list({c.content_hash: c for c in chunks if c.content_hash not in known}.values())
    if missing:
        logger.info("Embedding %d new chunk(s) of %s", len(missing), key)
        vectors = embed([c.embed_text for c in missing], model, name="index-repo")
        known |= {c.content_hash: vector_literal(v) for c, v in zip(missing, vectors, strict=True)}
    new_hashes = {c.content_hash for c in missing}

    with conn.transaction(), conn.cursor() as cur:
        cur.execute("DELETE FROM code_chunks WHERE repo = %s", (key,))
        cur.executemany(
            "INSERT INTO code_chunks (repo, path, symbol, kind, start_line, end_line, content,"
            " content_hash, model, embedding)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)",
            [
                (key, c.path, c.symbol, c.kind, c.start_line, c.end_line, c.text,
                 c.content_hash, model, known[c.content_hash])
                for c in chunks
            ],
        )  # fmt: skip
    return IndexStats(
        repo=key,
        files=files,
        skipped_files=skipped,
        chunks=len(chunks),
        embedded=len(missing),
        reused=sum(c.content_hash not in new_hashes for c in chunks),
    )


def indexed_model(conn: psycopg.Connection[tuple[object, ...]], repo_key: str) -> str | None:
    """The embedding model the repo was indexed with, or None if it has no index."""
    row = conn.execute(
        "SELECT model FROM code_chunks WHERE repo = %s LIMIT 1", (repo_key,)
    ).fetchone()
    return None if row is None else str(row[0])


def search_similar(
    conn: psycopg.Connection[tuple[object, ...]],
    repo_key: str,
    vector: list[float],
    k: int = 3,
) -> list[SimilarChunk]:
    """The ``k`` chunks of ``repo_key`` closest to ``vector`` (exact search, no vector index:
    fine for small repos)."""
    rows = conn.execute(
        "SELECT path, symbol, start_line, end_line, content, embedding <=> %s::vector AS distance"
        " FROM code_chunks WHERE repo = %s ORDER BY distance LIMIT %s",
        (vector_literal(vector), repo_key, k),
    ).fetchall()
    fields = ("path", "symbol", "start_line", "end_line", "text", "distance")
    return [SimilarChunk.model_validate(dict(zip(fields, row, strict=True))) for row in rows]
