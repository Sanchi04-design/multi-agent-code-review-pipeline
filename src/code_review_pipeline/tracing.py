"""Langfuse tracing (opt-in): one trace per review, one child per LLM call.

Turned on only when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are in .env (and
LANGFUSE_HOST for the EU region; the default is US cloud). Without them nothing is set up,
nothing is sent, and LLM calls are exactly as before.

How it fits together (OpenTelemetry, the standard tracing format Langfuse accepts):

    review_trace("review")            our span, the trace's root
      ├─ security, logic, ...         LiteLLM's "langfuse_otel" callback, one span per call
      ├─ critic, fixer
      └─ embed                        (named with llm_metadata(name))

Each LLM call passes the review span as ``litellm_parent_otel_span`` in its metadata, so
LiteLLM attaches its span (prompt, reply, tokens, cost, latency) under our root. Prompts
contain the code under review: with tracing on, that code is sent to Langfuse.
"""

import base64
import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager

import litellm
from dotenv import load_dotenv
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter

logger = logging.getLogger(__name__)

DEFAULT_HOST = "https://us.cloud.langfuse.com"  # same default as LiteLLM's callback
EXPORT_TIMEOUT_S = 10

_tracer: trace.Tracer | None = None
_provider: TracerProvider | None = None


def langfuse_enabled() -> bool:
    """True if both Langfuse keys are set (in the environment or .env)."""
    load_dotenv()
    return bool(os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"))


def _exporter() -> SpanExporter:
    host = (os.environ.get("LANGFUSE_HOST") or DEFAULT_HOST).rstrip("/")
    keys = f"{os.environ['LANGFUSE_PUBLIC_KEY']}:{os.environ['LANGFUSE_SECRET_KEY']}"
    auth = base64.b64encode(keys.encode()).decode()
    return OTLPSpanExporter(
        endpoint=f"{host}/api/public/otel/v1/traces",
        headers={"Authorization": f"Basic {auth}"},
        timeout=EXPORT_TIMEOUT_S,
    )


def get_tracer(exporter: SpanExporter | None = None) -> trace.Tracer | None:
    """The tracer for review spans, set up on first use; None if Langfuse is not configured.

    ``exporter`` is for tests (e.g. an in-memory one); the default sends to Langfuse.
    """
    global _tracer, _provider
    if _tracer is not None:
        return _tracer
    if exporter is None:
        if not langfuse_enabled():
            return None
        exporter = _exporter()
    provider = TracerProvider(resource=Resource.create({"service.name": "code-review-pipeline"}))
    provider.add_span_processor(BatchSpanProcessor(exporter))  # flushed at exit by the SDK
    _provider, _tracer = provider, provider.get_tracer("code_review_pipeline")
    if "langfuse_otel" not in litellm.callbacks:
        litellm.callbacks.append("langfuse_otel")
    logger.info("Tracing reviews to Langfuse")
    return _tracer


def flush() -> None:
    """Send the review spans now instead of in the background (also done at exit)."""
    if _provider is not None:
        _provider.force_flush()


def reset() -> None:
    """Forget the tracer (tests only)."""
    global _tracer, _provider
    if _provider is not None:
        _provider.shutdown()
    _tracer, _provider = None, None
    if "langfuse_otel" in litellm.callbacks:
        litellm.callbacks.remove("langfuse_otel")


@contextmanager
def review_trace(name: str, **attributes: str | bool | int) -> Iterator[None]:
    """Make everything inside one Langfuse trace called ``name`` (a no-op without Langfuse)."""
    tracer = get_tracer()
    if tracer is None:
        yield
        return
    with tracer.start_as_current_span(name, attributes={"langfuse.trace.name": name, **attributes}):
        yield


def llm_metadata(name: str) -> dict[str, object]:
    """LiteLLM ``metadata`` for one call: its name in Langfuse, and the current review span
    as its parent. Empty when tracing is off, so the call is unchanged."""
    if _tracer is None:
        return {}
    metadata: dict[str, object] = {"generation_name": name}
    span = trace.get_current_span()
    if span.get_span_context().is_valid:
        metadata["litellm_parent_otel_span"] = span
    return metadata
