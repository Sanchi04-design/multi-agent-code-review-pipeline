"""Tests for the webhook receiver. The queue is a fake: no Redis, no Celery, no GitHub."""

import hashlib
import hmac
import json
from typing import Any

import pytest
from fastapi.testclient import TestClient

from code_review_pipeline import webhook
from code_review_pipeline.webhook import create_app, verify_signature

SECRET = "test-webhook-secret"
SHA = "a" * 40


def sign(body: bytes, secret: str = SECRET) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def pr_event(action: str = "opened") -> dict[str, Any]:
    return {
        "action": action,
        "repository": {"full_name": "octo/demo"},
        "pull_request": {"number": 7, "head": {"sha": SHA}},
    }


@pytest.fixture
def queued() -> list[tuple[str, int, str]]:
    return []


@pytest.fixture
def client(queued: list[tuple[str, int, str]]) -> TestClient:
    def fake_enqueue(full_name: str, number: int, head_sha: str) -> bool:
        if (full_name, number, head_sha) in queued:
            return False  # duplicate delivery
        queued.append((full_name, number, head_sha))
        return True

    return TestClient(create_app(secret=SECRET, enqueue=fake_enqueue))


def post(client: TestClient, payload: Any, event: str = "pull_request", signature: str | None = ""):
    body = json.dumps(payload).encode() if not isinstance(payload, bytes) else payload
    headers = {"X-GitHub-Event": event, "Content-Type": "application/json"}
    if signature is not None:
        headers["X-Hub-Signature-256"] = signature or sign(body)
    return client.post("/webhook", content=body, headers=headers)


def test_github_docs_signature_example() -> None:
    # The worked example from GitHub's "Validating webhook deliveries" docs.
    assert verify_signature(
        "It's a Secret to Everybody",
        b"Hello, World!",
        "sha256=757107ea0eb2509fc211221cce984b8a37570b6d7586c22c46f4379c8b043e17",
    )


@pytest.mark.parametrize("action", ["opened", "synchronize", "reopened"])
def test_pr_event_is_queued(client: TestClient, queued, action: str) -> None:
    response = post(client, pr_event(action))
    assert response.status_code == 202
    assert response.json() == {"status": "queued"}
    assert queued == [("octo/demo", 7, SHA)]


@pytest.mark.parametrize("signature", [None, "sha256=" + "0" * 64, "sha1=abc", "not-a-signature"])
def test_bad_or_missing_signature_is_401(client: TestClient, queued, signature) -> None:
    response = post(client, pr_event(), signature=signature)
    assert response.status_code == 401
    assert queued == []


def test_signature_with_another_secret_is_401(client: TestClient, queued) -> None:
    body = json.dumps(pr_event()).encode()
    assert post(client, body, signature=sign(body, "wrong-secret")).status_code == 401
    assert queued == []


def test_ping_gets_pong(client: TestClient) -> None:
    response = post(client, {"zen": "Keep it simple."}, event="ping")
    assert (response.status_code, response.json()) == (200, {"status": "pong"})


@pytest.mark.parametrize("action", ["closed", "edited", "labeled"])
def test_other_pr_actions_are_ignored(client: TestClient, queued, action: str) -> None:
    response = post(client, pr_event(action))
    assert response.json()["status"] == "ignored"
    assert queued == []


def test_other_events_are_ignored(client: TestClient, queued) -> None:
    assert post(client, {"ref": "main"}, event="push").json()["status"] == "ignored"
    assert queued == []


def test_duplicate_delivery_is_not_queued_twice(client: TestClient, queued) -> None:
    post(client, pr_event())
    response = post(client, pr_event("synchronize"))
    assert (response.status_code, response.json()) == (200, {"status": "duplicate"})
    assert len(queued) == 1


@pytest.mark.parametrize(
    "payload", [b"not json", {"action": "opened"}, pr_event() | {"pull_request": None}]
)
def test_malformed_event_is_400(client: TestClient, queued, payload: Any) -> None:
    assert post(client, payload).status_code == 400
    assert queued == []


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_secret_comes_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(webhook, "load_dotenv", lambda: None)
    monkeypatch.delenv("GITHUB_WEBHOOK_SECRET", raising=False)
    with pytest.raises(ValueError, match="GITHUB_WEBHOOK_SECRET"):
        create_app()
    monkeypatch.setenv("GITHUB_WEBHOOK_SECRET", SECRET)
    client = TestClient(create_app(enqueue=lambda *args: True))
    assert post(client, pr_event()).status_code == 202
