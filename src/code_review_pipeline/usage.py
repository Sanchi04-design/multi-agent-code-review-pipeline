"""Count what one run costs: LLM calls, tokens, and the estimated price.

    with measure() as meter:
        run_review(...)
    meter.summary()  # Usage(calls=..., prompt_tokens=..., cost_usd=..., by_name={...})

The gateway calls ``record`` after every successful model reply. A meter lives in a
context variable, so calls made in LangGraph's worker threads (which copy the context)
count towards the run that started them. Outside ``measure`` nothing is recorded.

Cost is *estimated at paid API rates* from LiteLLM's price table: on the free tier the
actual bill is zero. Failed attempts that were retried are not counted.
"""

import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import litellm
from pydantic import BaseModel

logger = logging.getLogger(__name__)


class NameUsage(BaseModel):
    """Usage of one kind of call (e.g. "security", "critic", "repo-context")."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


class Usage(NameUsage):
    """Usage of a whole run, in total and per call name."""

    cost_known: bool = True  # False if a reply's price could not be looked up
    by_name: dict[str, NameUsage] = {}


class Meter:
    """Collects the calls of one run. Safe to use from several threads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._usage = Usage()

    def add(
        self, name: str, prompt_tokens: int, completion_tokens: int, cost: float | None
    ) -> None:
        with self._lock:
            for target in (self._usage, self._usage.by_name.setdefault(name, NameUsage())):
                target.calls += 1
                target.prompt_tokens += prompt_tokens
                target.completion_tokens += completion_tokens
                target.cost_usd += cost or 0.0
            if cost is None:
                self._usage.cost_known = False

    def summary(self) -> Usage:
        with self._lock:
            return self._usage.model_copy(deep=True)


_current: ContextVar[Meter | None] = ContextVar("usage_meter", default=None)


@contextmanager
def measure() -> Iterator[Meter]:
    """Count every model call made inside the block (and in threads it starts)."""
    meter = Meter()
    token = _current.set(meter)
    try:
        yield meter
    finally:
        _current.reset(token)


def _cost(response: object, model: str, call_type: str) -> float | None:
    try:
        return float(litellm.completion_cost(completion_response=response, model=model,
                                             call_type=call_type))  # fmt: skip
    except Exception as e:  # LiteLLM raises various errors for unknown prices
        logger.debug("No price for %s: %s", model, e)
        return None


def record(name: str, model: str, response: object, call_type: str = "completion") -> None:
    """Add one successful reply to the current run's meter (no-op outside ``measure``)."""
    meter = _current.get()
    if meter is None:
        return
    usage = getattr(response, "usage", None)
    prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion = int(getattr(usage, "completion_tokens", 0) or 0)
    meter.add(name, prompt, completion, _cost(response, model, call_type))
