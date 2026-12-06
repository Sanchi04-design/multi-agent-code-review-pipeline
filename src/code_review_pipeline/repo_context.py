"""Repo context for the reviewers (repo RAG): code from elsewhere in the repo that is
similar to the functions the diff changes.

    diff + checkout -> changed functions (ast) -> embed them -> nearest chunks in the index
                    -> drop the changed functions' own (old) chunks, at most one test
                    -> top 3, each cut to MAX_CHUNK_CHARS

Optional by design: with no DATABASE_URL, no checkout, no index for the repo, or any error,
the result is empty and the review runs exactly as it would without RAG. The index key is
the checkout's absolute path, the default of `index-repo PATH`.
"""

import logging
from pathlib import Path, PurePosixPath

import openai
import psycopg

from code_review_pipeline.analyzers import python_files
from code_review_pipeline.code_index import CodeChunk, chunk_source, indexed_model, search_similar
from code_review_pipeline.db import connect, database_url
from code_review_pipeline.diff_parser import parse_diff
from code_review_pipeline.gateway import LLMResponseError, embed
from code_review_pipeline.models import SimilarChunk

logger = logging.getLogger(__name__)

TOP_K = 3
MAX_TEST_CHUNKS = 1  # tests show intended behaviour, but shouldn't crowd out app code
MAX_QUERIES = 5  # changed functions embedded per review
CANDIDATES_PER_QUERY = 8
MAX_CHUNK_CHARS = 1_500  # so the whole context stays under ~4,500 characters


def is_test_path(path: str) -> bool:
    p = PurePosixPath(path)
    return (
        "tests" in p.parts[:-1]
        or "test" in p.parts[:-1]
        or p.name.startswith("test_")
        or p.name.endswith("_test.py")
        or p.name == "conftest.py"
    )


def changed_chunks(diff_text: str, code_dir: Path) -> list[CodeChunk]:
    """The functions/methods in the checkout that contain at least one added line."""
    found: list[CodeChunk] = []
    for file in parse_diff(diff_text):
        if file.is_removed_file or not python_files(code_dir, [file.path]):
            continue  # python_files drops unsafe or missing paths from the untrusted diff
        added = {
            line.target_line_no
            for hunk in file
            for line in hunk
            if line.is_added and line.target_line_no is not None
        }
        try:
            chunks = chunk_source(file.path, (code_dir / file.path).read_text(encoding="utf-8"))
        except (OSError, SyntaxError, ValueError, RecursionError):
            continue
        found += [c for c in chunks if any(c.start_line <= n <= c.end_line for n in added)]
    return found


def pick(
    candidates: list[SimilarChunk],
    exclude: set[tuple[str, str]],
    k: int = TOP_K,
    max_tests: int = MAX_TEST_CHUNKS,
) -> list[SimilarChunk]:
    """The ``k`` closest distinct chunks, skipping ``exclude`` (path, symbol) pairs and
    taking at most ``max_tests`` test chunks. Long chunks are cut to MAX_CHUNK_CHARS."""
    chosen: list[SimilarChunk] = []
    seen = set(exclude)
    tests = 0
    for chunk in sorted(candidates, key=lambda c: c.distance):
        key = (chunk.path, chunk.symbol)
        if key in seen:
            continue
        if is_test_path(chunk.path):
            if tests >= max_tests:
                continue
            tests += 1
        seen.add(key)
        chosen.append(chunk.model_copy(update={"text": chunk.text[:MAX_CHUNK_CHARS]}))
        if len(chosen) == k:
            break
    return chosen


def find_repo_context(diff_text: str, code_dir: Path | None) -> list[SimilarChunk]:
    """Similar code from the repo's index, or [] if RAG is off or anything is missing."""
    url = database_url()
    if url is None or code_dir is None:
        return []
    key = str(code_dir.resolve())
    queries = changed_chunks(diff_text, code_dir)[:MAX_QUERIES]
    if not queries:
        return []
    try:
        with connect(url) as conn:
            model = indexed_model(conn, key)
            if model is None:
                logger.info("No code index for %s (see index-repo): no repo context", key)
                return []
            vectors = embed([q.embed_text for q in queries], model, name="repo-context")
            candidates = [
                c for v in vectors for c in search_similar(conn, key, v, CANDIDATES_PER_QUERY)
            ]
    except (psycopg.Error, openai.APIError, LLMResponseError) as e:
        logger.warning("Reviewing without repo context: %s: %s", type(e).__name__, e)
        return []
    return pick(candidates, {(q.path, q.symbol) for q in queries})
