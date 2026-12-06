"""Tests for Langfuse tracing. Spans go to an in-memory exporter: nothing leaves the machine,
and LiteLLM is a fake (its langfuse_otel callback never runs)."""

from pathlib import Path
from typing import Any

import litellm
import pytest
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from code_review_pipeline import gateway, graph, tracing
from code_review_pipeline.gateway import complete_structured
from code_review_pipeline.models import CriticOutput
from code_review_pipeline.reviewer import Specialist
from code_review_pipeline.tracing import get_tracer, llm_metadata, review_trace


@pytest.fixture
def spans() -> InMemorySpanExporter:
    """Tracing on, with spans kept in memory."""
    exporter = InMemorySpanExporter()
    assert get_tracer(exporter) is not None
    return exporter


def finished(exporter: InMemorySpanExporter) -> list[ReadableSpan]:
    tracing.flush()
    return list(exporter.get_finished_spans())


# --- off by default -----------------------------------------------------------------------


def test_off_without_keys() -> None:
    assert not tracing.langfuse_enabled()  # conftest blanks the keys
    assert get_tracer() is None
    with review_trace("review"):
        assert llm_metadata("security") == {}
    assert "langfuse_otel" not in litellm.callbacks


def test_llm_calls_are_unchanged_without_tracing(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def fake_completion(**kwargs: Any) -> Any:
        calls.append(kwargs)
        return litellm.ModelResponse(
            choices=[{"message": {"role": "assistant", "content": '{"verdicts": []}'}}]
        )

    monkeypatch.setattr(litellm, "completion", fake_completion)
    complete_structured("s", "u", CriticOutput, model="gemini/m", name="critic")
    assert calls[0]["metadata"] is None


def test_on_with_both_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    assert not tracing.langfuse_enabled()  # the secret key is still blank
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    assert tracing.langfuse_enabled()


def test_exporter_goes_to_the_langfuse_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-1")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-2")
    monkeypatch.setenv("LANGFUSE_HOST", "https://cloud.langfuse.com/")
    made: dict[str, Any] = {}
    monkeypatch.setattr(tracing, "OTLPSpanExporter", lambda **kwargs: made.update(kwargs) or
                        InMemorySpanExporter())  # fmt: skip
    assert get_tracer() is not None
    assert made["endpoint"] == "https://cloud.langfuse.com/api/public/otel/v1/traces"
    assert made["headers"] == {"Authorization": "Basic cGstbGYtMTpzay1sZi0y"}  # pk:sk, base64
    assert "langfuse_otel" in litellm.callbacks  # LiteLLM sends each call's span


# --- one trace per review -------------------------------------------------------------------


def test_llm_calls_are_named_and_hang_under_the_review(spans: InMemorySpanExporter) -> None:
    with review_trace("review", fix=False):
        metadata = llm_metadata("security")
    [root] = finished(spans)
    assert root.name == "review" and root.attributes is not None
    assert root.attributes["langfuse.trace.name"] == "review"
    assert metadata["generation_name"] == "security"
    parent = metadata["litellm_parent_otel_span"]
    assert parent.get_span_context().span_id == root.context.span_id  # type: ignore[attr-defined]


def test_call_outside_a_review_has_only_a_name(spans: InMemorySpanExporter) -> None:
    assert llm_metadata("index-repo") == {"generation_name": "index-repo"}


def test_gateway_passes_the_metadata(spans: InMemorySpanExporter, monkeypatch) -> None:
    calls: list[dict[str, Any]] = []

    def fake_completion(**kwargs: Any) -> Any:
        calls.append(kwargs)
        return litellm.ModelResponse(
            choices=[{"message": {"role": "assistant", "content": '{"verdicts": []}'}}]
        )

    monkeypatch.setattr(litellm, "completion", fake_completion)
    with review_trace("review"):
        complete_structured("s", "u", CriticOutput, model="gemini/m", name="critic")
    assert calls[0]["metadata"]["generation_name"] == "critic"
    assert "litellm_parent_otel_span" in calls[0]["metadata"]


def test_every_reviewer_thread_is_in_the_review_trace(
    spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The four reviewers run in LangGraph's thread pool; each must still see the review span."""
    parents: dict[str, int] = {}

    def fake_review(diff: str, specialist: Specialist, model: Any, hints: Any, context: Any):
        span = llm_metadata(specialist.name).get("litellm_parent_otel_span")
        parents[specialist.name] = span.get_span_context().span_id if span else 0  # type: ignore[attr-defined]
        return []

    monkeypatch.setattr(graph, "review_diff", fake_review)
    monkeypatch.setattr(graph, "critique", lambda diff, findings, m, model: findings)
    graph.run_review("any diff", max_concurrency=4)
    [root] = finished(spans)
    assert root.name == "review"
    assert parents == {n: root.context.span_id for n in ("security", "logic", "performance",
                                                          "style")}  # fmt: skip


def test_embeddings_are_named(spans: InMemorySpanExporter, monkeypatch) -> None:
    calls: list[dict[str, Any]] = []

    def fake_embedding(**kwargs: Any) -> Any:
        calls.append(kwargs)
        data = [{"embedding": [0.0] * gateway.EMBEDDING_DIM} for _ in kwargs["input"]]
        return litellm.EmbeddingResponse(data=data)

    monkeypatch.setattr(litellm, "embedding", fake_embedding)
    gateway.embed(["x"], "gemini/emb", name="repo-context")
    assert calls[0]["metadata"] == {"generation_name": "repo-context"}
