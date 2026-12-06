"""GitHub webhook receiver (FastAPI).

GitHub POSTs an event here when a PR is opened, updated or reopened. We:
1. check the HMAC signature: GitHub hashes the body with the shared webhook secret
   (X-Hub-Signature-256), so a request without the right hash is not from GitHub -> 401;
2. keep only pull_request events with action opened / synchronize (new push) / reopened;
3. enqueue a review job and answer 202 right away (GitHub gives up after 10 seconds).

Run it (the factory reads GITHUB_WEBHOOK_SECRET from .env):
    uv run uvicorn code_review_pipeline.webhook:create_app --factory --port 8000
"""

import hashlib
import hmac
import json
import logging
import os
from collections.abc import Callable
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)

WEBHOOK_SECRET_ENV = "GITHUB_WEBHOOK_SECRET"
PR_ACTIONS = {"opened", "synchronize", "reopened"}

# (repo full name, PR number, head SHA) -> True if queued, False if a duplicate.
Enqueue = Callable[[str, int, str], bool]


def verify_signature(secret: str, body: bytes, signature: str | None) -> bool:
    """True if ``signature`` is GitHub's "sha256=<hex>" HMAC of ``body`` with ``secret``."""
    if not signature or not signature.startswith("sha256="):
        return False
    expected = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature)  # constant time: no timing leaks


def _default_enqueue(full_name: str, number: int, head_sha: str) -> bool:
    from code_review_pipeline.tasks import enqueue_review  # needs Redis: import on use

    return enqueue_review(full_name, number, head_sha)


def create_app(secret: str | None = None, enqueue: Enqueue | None = None) -> FastAPI:
    if secret is None:
        load_dotenv()
        secret = os.environ.get(WEBHOOK_SECRET_ENV)
    if not secret:
        raise ValueError(f"set {WEBHOOK_SECRET_ENV} in .env (see .env.example)")
    queue = enqueue or _default_enqueue
    app = FastAPI(title="code-review-pipeline webhook")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/webhook")
    async def webhook(
        request: Request,
        x_github_event: str | None = Header(default=None),
        x_hub_signature_256: str | None = Header(default=None),
    ) -> JSONResponse:
        body = await request.body()
        if not verify_signature(secret, body, x_hub_signature_256):
            raise HTTPException(status_code=401, detail="bad signature")
        if x_github_event == "ping":
            return JSONResponse({"status": "pong"})
        if x_github_event != "pull_request":
            return JSONResponse({"status": "ignored", "reason": f"event {x_github_event}"})
        try:
            event: dict[str, Any] = json.loads(body)
            action = event["action"]
            full_name = event["repository"]["full_name"]
            number = int(event["pull_request"]["number"])
            head_sha = event["pull_request"]["head"]["sha"]
        except (ValueError, KeyError, TypeError) as e:
            raise HTTPException(status_code=400, detail="malformed pull_request event") from e
        if action not in PR_ACTIONS:
            return JSONResponse({"status": "ignored", "reason": f"action {action}"})
        if not queue(full_name, number, head_sha):
            return JSONResponse({"status": "duplicate"})
        logger.info("Queued review of %s#%d at %s", full_name, number, head_sha[:7])
        return JSONResponse({"status": "queued"}, status_code=202)

    return app
