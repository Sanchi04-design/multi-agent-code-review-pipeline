"""Tests for the queue. Redis and Celery's broker are fakes: nothing is sent anywhere."""

from typing import Any

import pytest

from code_review_pipeline import tasks
from code_review_pipeline.models import ReviewReport
from code_review_pipeline.pr_job import PRJobResult

SHA = "a" * 40


class FakeRedis:
    def __init__(self) -> None:
        self.keys: dict[str, tuple[str, int]] = {}

    def set(self, key: str, value: str, nx: bool, ex: int) -> bool | None:
        assert nx  # only set if absent: that is the dedupe
        if key in self.keys:
            return None
        self.keys[key] = (value, ex)
        return True


@pytest.fixture
def fake_queue(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {"redis": FakeRedis(), "delayed": []}
    monkeypatch.setattr(tasks, "_redis", lambda: state["redis"])
    monkeypatch.setattr(tasks.review_pr, "delay", lambda *args: state["delayed"].append(args))
    return state


def test_enqueue_claims_the_head_sha_then_queues(fake_queue) -> None:
    assert tasks.enqueue_review("octo/demo", 7, SHA) is True
    assert fake_queue["delayed"] == [("octo/demo", 7, SHA)]
    key = f"crp:review:octo/demo#7@{SHA}"
    assert fake_queue["redis"].keys[key][1] == 24 * 60 * 60


def test_same_head_sha_is_queued_once(fake_queue) -> None:
    tasks.enqueue_review("octo/demo", 7, SHA)
    assert tasks.enqueue_review("octo/demo", 7, SHA) is False
    assert len(fake_queue["delayed"]) == 1


def test_new_push_gets_its_own_job(fake_queue) -> None:
    tasks.enqueue_review("octo/demo", 7, SHA)
    assert tasks.enqueue_review("octo/demo", 7, "b" * 40) is True
    assert len(fake_queue["delayed"]) == 2


def test_task_runs_the_pr_job_for_that_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def fake_job(full_name: str, number: int, **kwargs: Any) -> PRJobResult:
        calls.append({"repo": full_name, "number": number, **kwargs})
        return PRJobResult(
            status="posted",
            repo=full_name,
            number=number,
            head_sha=SHA,
            report=ReviewReport(findings=[]),
            review=None,
        )

    monkeypatch.setattr(tasks, "review_pull_request", fake_job)
    assert tasks.review_pr("octo/demo", 7, SHA) == "posted"  # a task called directly runs here
    assert calls == [{"repo": "octo/demo", "number": 7, "expected_head_sha": SHA}]


def test_worker_takes_one_job_at_a_time_and_has_a_time_limit() -> None:
    assert tasks.celery_app.conf.worker_prefetch_multiplier == 1
    assert tasks.celery_app.conf.task_time_limit == 30 * 60
