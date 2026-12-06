"""LLM gateway: the only place that talks to a model.

``complete_structured`` sends a system + user prompt through LiteLLM, asks for a reply that
matches a Pydantic model (structured output), validates it, and retries when the provider
is rate-limiting or briefly down: after the wait the provider asks for on a rate limit,
otherwise with exponential backoff. ``embed`` turns texts into vectors (for the code
index), with the same retries.
"""

import os
import re

import litellm
from dotenv import load_dotenv
from litellm.exceptions import (
    InternalServerError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
)
from pydantic import BaseModel, ValidationError
from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from code_review_pipeline.tracing import llm_metadata
from code_review_pipeline.usage import record

DEFAULT_MODEL_ENV = "REVIEW_MODEL_DEV"
EMBEDDING_MODEL_ENV = "EMBEDDING_MODEL"
DEFAULT_EMBEDDING_MODEL = "gemini/gemini-embedding-001"
EMBEDDING_DIM = 768  # Gemini can return 3072; 768 is plenty for code search and 4x smaller
EMBED_BATCH = 50  # texts per request (Gemini's batch limit is 100)
MAX_ATTEMPTS = 4
# Seconds to wait for one reply. LiteLLM's default is 600s, so a stuck request used to stall
# for 10 minutes before the retry kicked in. A timeout raises Timeout, which we retry.
REQUEST_TIMEOUT_S = 60

# Errors that usually go away if we wait: rate limits (429), timeouts, provider-side 5xx.
# Anything else (bad key, unknown model, bad request) is raised immediately.
RETRYABLE_ERRORS = (RateLimitError, Timeout, ServiceUnavailableError, InternalServerError)

# A rate limit asking us to wait longer than this is a used-up quota, not a brief spike:
# our retries would all fail too, so we raise at once.
MAX_RETRY_AFTER_S = 300

# How Gemini says how long to wait: "Please retry in 39.04s" or "retryDelay": "39s".
_RETRY_DELAY_PATTERN = re.compile(r'retry in ([\d.]+)s|"retryDelay":\s*"([\d.]+)s"')

litellm.suppress_debug_info = True  # stop LiteLLM printing "Give Feedback" banners on errors


class LLMResponseError(Exception):
    """The model replied, but not with valid JSON matching the requested schema."""


def _retry_after_seconds(error: RateLimitError) -> float | None:
    """How long the provider asks us to wait, from a retry-after header or the message."""
    headers = {k.lower(): v for k, v in (error.headers or {}).items()}
    try:
        return float(headers["retry-after"])
    except (KeyError, ValueError):
        pass
    match = _RETRY_DELAY_PATTERN.search(str(error))
    return float(match.group(1) or match.group(2)) if match else None


def _is_hard_quota(error: RateLimitError) -> bool:
    """True if waiting a few seconds cannot help: zero quota, or a wait of many minutes."""
    if "limit: 0" in str(error):  # e.g. a model with no free-tier quota at all
        return True
    wait = _retry_after_seconds(error)
    return wait is not None and wait > MAX_RETRY_AFTER_S


def _should_retry(error: BaseException) -> bool:
    if isinstance(error, RateLimitError) and _is_hard_quota(error):
        return False
    return isinstance(error, RETRYABLE_ERRORS)


_backoff = wait_exponential_jitter(multiplier=2, max=30)  # ~2s, 4s, 8s (+ up to 1s jitter)


def _wait_seconds(retry_state: RetryCallState) -> float:
    """How long to sleep before the next attempt.

    On a rate limit that says how long to wait, wait that long plus 1s (waits over
    MAX_RETRY_AFTER_S never get here: those errors are not retried). Otherwise back off.
    """
    error = retry_state.outcome.exception() if retry_state.outcome else None
    if isinstance(error, RateLimitError):
        delay = _retry_after_seconds(error)
        if delay is not None:
            return delay + 1
    return _backoff(retry_state)


@retry(
    retry=retry_if_exception(_should_retry),
    wait=_wait_seconds,
    stop=stop_after_attempt(MAX_ATTEMPTS),
    reraise=True,  # after the last attempt, raise the original error, not tenacity's wrapper
)
def _completion_text(
    model: str, system: str, user: str, response_model: type[BaseModel], name: str
) -> str | None:
    metadata = llm_metadata(name)  # empty unless Langfuse tracing is on
    response = litellm.completion(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        response_format=response_model,
        timeout=REQUEST_TIMEOUT_S,
        metadata=metadata or None,
    )
    record(name, model, response)  # tokens and estimated cost, when a run is measured
    content: str | None = response.choices[0].message.content
    return content


def complete_structured[T: BaseModel](
    system: str,
    user: str,
    response_model: type[T],
    model: str | None = None,
    name: str | None = None,
) -> T:
    """Ask the model for a reply shaped like ``response_model`` and return it validated.

    ``model`` is a LiteLLM model string such as "gemini/gemini-3.5-flash-lite"; if omitted, it is
    read from the REVIEW_MODEL_DEV environment variable (loaded from .env). ``name`` labels
    the call in Langfuse traces (default: the response model's name).
    """
    load_dotenv()  # reads .env into os.environ; never overrides variables already set
    model = model or os.environ.get(DEFAULT_MODEL_ENV)
    if not model:
        raise ValueError(f"No model given and {DEFAULT_MODEL_ENV} is not set (see .env.example)")

    text = _completion_text(model, system, user, response_model, name or response_model.__name__)
    if not text:
        raise LLMResponseError(f"{model} returned an empty reply")
    try:
        return response_model.model_validate_json(text)
    except ValidationError as e:
        raise LLMResponseError(f"{model} reply did not match {response_model.__name__}: {e}") from e


def embedding_model() -> str:
    """EMBEDDING_MODEL from the environment / .env, else gemini/gemini-embedding-001."""
    load_dotenv()
    return os.environ.get(EMBEDDING_MODEL_ENV) or DEFAULT_EMBEDDING_MODEL


@retry(
    retry=retry_if_exception(_should_retry),
    wait=_wait_seconds,
    stop=stop_after_attempt(MAX_ATTEMPTS),
    reraise=True,
)
def _embedding_batch(model: str, texts: list[str], name: str) -> list[list[float]]:
    metadata = llm_metadata(name)
    response = litellm.embedding(
        model=model,
        input=texts,
        dimensions=EMBEDDING_DIM,
        timeout=REQUEST_TIMEOUT_S,
        metadata=metadata or None,
    )
    record(name, model, response, call_type="embedding")
    vectors = [list(item["embedding"]) for item in response.data]
    if len(vectors) != len(texts) or any(len(v) != EMBEDDING_DIM for v in vectors):
        raise LLMResponseError(
            f"{model} returned {len(vectors)} embedding(s) for {len(texts)} text(s), "
            f"or not {EMBEDDING_DIM} numbers each"
        )
    return vectors


def embed(texts: list[str], model: str | None = None, name: str = "embed") -> list[list[float]]:
    """One EMBEDDING_DIM-number vector per text, in order. Similar texts get nearby vectors.
    ``name`` labels the call in Langfuse traces."""
    model = model or embedding_model()
    vectors: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH):
        vectors += _embedding_batch(model, texts[start : start + EMBED_BATCH], name)
    return vectors
