"""Tests for run measurement: calls, tokens and estimated cost. No network: model replies are
fakes, and prices come from LiteLLM's bundled price table."""

from typing import Any

import litellm
import pytest

from code_review_pipeline import gateway, graph
from code_review_pipeline.gateway import complete_structured
from code_review_pipeline.models import CriticOutput, Finding
from code_review_pipeline.reviewer import Specialist
from code_review_pipeline.usage import measure, record

MODEL = "gemini/gemini-3.5-flash-lite"  # $0.30 / M input, $2.50 / M output in the table


def reply(prompt: int = 1000, completion: int = 200, content: str = '{"verdicts": []}') -> Any:
    return litellm.ModelResponse(
        model="gemini-3.5-flash-lite",
        choices=[{"message": {"role": "assistant", "content": content}}],
        usage={"prompt_tokens": prompt, "completion_tokens": completion,
               "total_tokens": prompt + completion},
    )  # fmt: skip


def test_nothing_is_recorded_outside_measure() -> None:
    record("critic", MODEL, reply())  # no meter: a no-op, no error


def test_tokens_and_cost_per_name() -> None:
    with measure() as meter:
        record("security", MODEL, reply(1000, 200))
        record("security", MODEL, reply(500, 100))
        record("critic", MODEL, reply(2000, 0))
    got = meter.summary()
    assert (got.calls, got.prompt_tokens, got.completion_tokens) == (3, 3500, 300)
    assert got.cost_usd == pytest.approx(3500 * 0.3e-6 + 300 * 2.5e-6)
    assert got.cost_known
    assert got.by_name["security"].calls == 2
    assert got.by_name["critic"].prompt_tokens == 2000


def test_unknown_price_is_flagged(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_price(**kwargs: Any) -> float:
        raise litellm.exceptions.NotFoundError("no price", "gemini", "x")

    monkeypatch.setattr(litellm, "completion_cost", no_price)
    with measure() as meter:
        record("critic", "gemini/mystery", reply())
    got = meter.summary()
    assert got.calls == 1 and got.cost_usd == 0.0 and not got.cost_known


def test_measures_do_not_leak_into_each_other() -> None:
    with measure() as outer:
        with measure() as inner:
            record("logic", MODEL, reply())
        record("critic", MODEL, reply())
    assert inner.summary().calls == 1 and outer.summary().calls == 1


def test_gateway_records_completions_and_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: reply(1200, 80))

    def fake_embedding(**kwargs: Any) -> Any:
        data = [{"embedding": [0.0] * gateway.EMBEDDING_DIM} for _ in kwargs["input"]]
        tokens = {"prompt_tokens": 40, "total_tokens": 40}
        return litellm.EmbeddingResponse(model="gemini-embedding-001", data=data, usage=tokens)

    monkeypatch.setattr(litellm, "embedding", fake_embedding)
    with measure() as meter:
        complete_structured("s", "u", CriticOutput, model=MODEL, name="critic")
        gateway.embed(["a", "b"], "gemini/gemini-embedding-001", name="repo-context")
    got = meter.summary()
    assert got.by_name["critic"].completion_tokens == 80
    assert got.by_name["repo-context"].prompt_tokens == 40
    assert got.by_name["repo-context"].cost_usd == pytest.approx(40 * 0.15e-6)


def test_reviewer_threads_count_towards_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_review(diff: str, specialist: Specialist, model: Any, hints: Any, context: Any):
        record(specialist.name, MODEL, reply())  # as the gateway would, inside a worker thread
        return []

    monkeypatch.setattr(graph, "review_diff", fake_review)
    monkeypatch.setattr(graph, "critique", lambda diff, findings, m, model: findings)
    with measure() as meter:
        graph.run_review("any diff", max_concurrency=4)
    assert meter.summary().calls == 4
    assert set(meter.summary().by_name) == {"security", "logic", "performance", "style"}


def test_detailed_run_keeps_the_findings_before_the_critic(monkeypatch) -> None:
    def finding(category: str) -> Finding:
        return Finding(file="a.py", line_start=1, line_end=1, category=category,  # type: ignore[arg-type]
                       severity="low", confidence=0.5, explanation=category)  # fmt: skip

    def fake_review(diff: str, specialist: Specialist, model: Any, hints: Any, context: Any):
        return [finding(next(iter(specialist.categories)))]

    def strict_critic(diff: str, findings: list[Finding], m: float, model: Any) -> list[Finding]:
        return [f for f in findings if f.category == "security"]

    monkeypatch.setattr(graph, "review_diff", fake_review)
    monkeypatch.setattr(graph, "critique", strict_critic)
    run = graph.run_review_detailed("any diff")
    assert sorted(f.category for f in run.pre_critic) == ["logic", "performance", "security",
                                                           "style"]  # fmt: skip
    assert [f.category for f in run.report.findings] == ["security"]
