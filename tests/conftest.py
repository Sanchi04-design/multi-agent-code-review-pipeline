"""Shared test setup."""

from collections.abc import Iterator

import pytest

from code_review_pipeline import tracing


@pytest.fixture(autouse=True)
def no_database_or_tracing(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Tests never write to the developer's database or send traces to Langfuse, even if
    .env sets DATABASE_URL or the Langfuse keys.

    Empty values (not deleted ones) are needed: load_dotenv never overrides a variable that
    is already set, so a deleted one would come back from .env.
    """
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "")
    tracing.reset()
    yield
    tracing.reset()
