"""Tests for the LLM gateway. litellm.completion is replaced by a fake: no network, no cost."""

from typing import Any

import litellm
import pytest
from litellm.exceptions import AuthenticationError, RateLimitError, Timeout

from code_review_pipeline import gateway
from code_review_pipeline.gateway import (
    MAX_ATTEMPTS,
    REQUEST_TIMEOUT_S,
    LLMResponseError,
    complete_structured,
)
from code_review_pipeline.models import ReviewerOutput

MODEL = "gemini/test-model"

FINDING_JSON = (
    '{"findings": [{"file": "app/db.py", "line_start": 2, "line_end": 2,'
    ' "category": "security", "severity": "high", "confidence": 0.9,'
    ' "explanation": "SQL injection via f-string."}]}'
)


def reply(content: str) -> litellm.ModelResponse:
    return litellm.ModelResponse(choices=[{"message": {"role": "assistant", "content": content}}])


class FakeCompletion:
    """Stands in for litellm.completion: returns or raises the queued outcomes in order."""

    def __init__(self, *outcomes: Any) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Replace tenacity's sleep: records each wait (in seconds) instead of sleeping."""
    recorded: list[float] = []
    monkeypatch.setattr(gateway._completion_text.retry, "sleep", recorded.append)
    return recorded


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch, sleeps: list[float]):
    """Install a FakeCompletion. Retry waits are recorded, not slept, so tests are instant."""

    def install(*outcomes: Any) -> FakeCompletion:
        f = FakeCompletion(*outcomes)
        monkeypatch.setattr(litellm, "completion", f)
        return f

    return install


def rate_limit(
    message: str = "429 slow down", headers: dict[str, str] | None = None
) -> RateLimitError:
    return RateLimitError(message=message, llm_provider="gemini", model=MODEL, headers=headers)


def test_valid_reply_is_parsed(fake) -> None:
    fake(reply(FINDING_JSON))
    out = complete_structured("sys", "user", ReviewerOutput, model=MODEL)
    assert isinstance(out, ReviewerOutput)
    assert out.findings[0].line_start == 2


def test_passes_model_messages_and_schema(fake) -> None:
    f = fake(reply('{"findings": []}'))
    complete_structured("be a reviewer", "the diff", ReviewerOutput, model=MODEL)
    call = f.calls[0]
    assert call["model"] == MODEL
    assert call["messages"] == [
        {"role": "system", "content": "be a reviewer"},
        {"role": "user", "content": "the diff"},
    ]
    assert call["response_format"] is ReviewerOutput
    assert call["timeout"] == REQUEST_TIMEOUT_S


def test_timeout_is_retried(fake) -> None:
    f = fake(Timeout(message="timed out", model=MODEL, llm_provider="gemini"), reply("{}"))
    assert complete_structured("sys", "user", ReviewerOutput, model=MODEL).findings == []
    assert len(f.calls) == 2


def test_default_model_comes_from_env(fake, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REVIEW_MODEL_DEV", "gemini/from-env")
    f = fake(reply('{"findings": []}'))
    complete_structured("sys", "user", ReviewerOutput)
    assert f.calls[0]["model"] == "gemini/from-env"


def test_retries_after_rate_limit_then_succeeds(fake) -> None:
    f = fake(rate_limit(), rate_limit(), reply('{"findings": []}'))
    out = complete_structured("sys", "user", ReviewerOutput, model=MODEL)
    assert out.findings == []
    assert len(f.calls) == 3


def test_gives_up_after_max_attempts(fake) -> None:
    f = fake(*[rate_limit() for _ in range(MAX_ATTEMPTS)])
    with pytest.raises(RateLimitError):
        complete_structured("sys", "user", ReviewerOutput, model=MODEL)
    assert len(f.calls) == MAX_ATTEMPTS


def test_auth_error_is_not_retried(fake) -> None:
    f = fake(AuthenticationError(message="bad key", llm_provider="gemini", model=MODEL))
    with pytest.raises(AuthenticationError):
        complete_structured("sys", "user", ReviewerOutput, model=MODEL)
    assert len(f.calls) == 1


@pytest.mark.parametrize("content", ["not json", '{"findings": [{"file": "x"}]}', ""])
def test_invalid_reply_raises_llm_response_error(fake, content: str) -> None:
    fake(reply(content))
    with pytest.raises(LLMResponseError):
        complete_structured("sys", "user", ReviewerOutput, model=MODEL)


@pytest.mark.parametrize(
    "error",
    [
        # No quota at all for this model (Gemini still suggests a short retry).
        rate_limit("Quota exceeded for metric: free_tier_requests, limit: 0. Please retry in 39s."),
        # Daily quota used up: the provider asks us to wait two hours.
        rate_limit('Quota exceeded. "retryDelay": "7200s"'),
        rate_limit("429 slow down", headers={"Retry-After": "3600"}),
    ],
    ids=["limit-0", "retry-delay-hours", "retry-after-header"],
)
def test_hard_quota_fails_fast_without_retrying(fake, error: RateLimitError) -> None:
    f = fake(error, reply('{"findings": []}'))
    with pytest.raises(RateLimitError):
        complete_structured("sys", "user", ReviewerOutput, model=MODEL)
    assert len(f.calls) == 1


def test_short_retry_delay_is_still_retried(fake) -> None:
    f = fake(rate_limit("Quota exceeded, limit: 15. Please retry in 5.2s."), reply("{}"))
    assert complete_structured("sys", "user", ReviewerOutput, model=MODEL).findings == []
    assert len(f.calls) == 2


def test_rate_limit_waits_for_the_requested_delay(fake, sleeps: list[float]) -> None:
    fake(rate_limit("Quota exceeded, limit: 15. Please retry in 28.79s."), reply("{}"))
    complete_structured("sys", "user", ReviewerOutput, model=MODEL)
    assert sleeps == [pytest.approx(29.79)]  # the provider's delay + 1s


def test_retry_after_header_sets_the_wait(fake, sleeps: list[float]) -> None:
    fake(rate_limit(headers={"Retry-After": "10"}), reply("{}"))
    complete_structured("sys", "user", ReviewerOutput, model=MODEL)
    assert sleeps == [11.0]


def test_rate_limit_without_delay_uses_backoff(fake, sleeps: list[float]) -> None:
    fake(rate_limit("429 slow down"), reply("{}"))
    complete_structured("sys", "user", ReviewerOutput, model=MODEL)
    assert len(sleeps) == 1 and 2.0 <= sleeps[0] <= 3.0  # first backoff: 2s + up to 1s jitter


def test_timeout_uses_backoff_not_a_provider_delay(fake, sleeps: list[float]) -> None:
    fake(Timeout(message="Please retry in 99s", model=MODEL, llm_provider="gemini"), reply("{}"))
    complete_structured("sys", "user", ReviewerOutput, model=MODEL)
    assert len(sleeps) == 1 and 2.0 <= sleeps[0] <= 3.0


# --- embed ------------------------------------------------------------------------------


class FakeEmbedding:
    """Stands in for litellm.embedding: one vector per input text, [index, 0, 0, ...]."""

    def __init__(self, dim: int = gateway.EMBEDDING_DIM, *errors: Exception) -> None:
        self.dim, self.errors = dim, list(errors)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.errors:
            raise self.errors.pop(0)
        data = [
            {"embedding": [float(i)] + [0.0] * (self.dim - 1)} for i in range(len(kwargs["input"]))
        ]
        return litellm.EmbeddingResponse(data=data)


def test_embed_batches_and_keeps_order(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_embedding = FakeEmbedding()
    monkeypatch.setattr(litellm, "embedding", fake_embedding)
    vectors = gateway.embed([f"t{i}" for i in range(gateway.EMBED_BATCH + 3)], "gemini/emb")
    assert len(vectors) == gateway.EMBED_BATCH + 3
    assert [len(c["input"]) for c in fake_embedding.calls] == [gateway.EMBED_BATCH, 3]
    assert vectors[gateway.EMBED_BATCH][0] == 0.0  # first text of the second batch
    first = fake_embedding.calls[0]
    assert (first["model"], first["dimensions"]) == ("gemini/emb", gateway.EMBEDDING_DIM)
    assert first["timeout"] == REQUEST_TIMEOUT_S


def test_embed_rejects_wrong_sized_vectors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "embedding", FakeEmbedding(dim=3072))
    with pytest.raises(LLMResponseError, match="768"):
        gateway.embed(["x"], "gemini/emb")


def test_embed_retries_a_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gateway._embedding_batch.retry, "sleep", lambda s: None)
    fake_embedding = FakeEmbedding(gateway.EMBEDDING_DIM, Timeout("slow", MODEL, "gemini"))
    monkeypatch.setattr(litellm, "embedding", fake_embedding)
    assert len(gateway.embed(["x"], "gemini/emb")) == 1
    assert len(fake_embedding.calls) == 2


def test_embedding_model_default_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_MODEL", "")
    assert gateway.embedding_model() == "gemini/gemini-embedding-001"
    monkeypatch.setenv("EMBEDDING_MODEL", "gemini/other")
    assert gateway.embedding_model() == "gemini/other"
