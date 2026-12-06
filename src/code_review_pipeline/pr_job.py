"""Review one pull request end to end: read it, review (and fix), post one review.

    token -> diff + head SHA -> shallow fetch of the head commit into a temp dir
          -> run_review(diff, code_dir=checkout, repo=checkout if fixing)
          -> head SHA unchanged? -> post the review

The checkout only copies files; nothing in it runs except the tests, inside the Docker
sandbox (Phase 3). The temp dir is deleted afterwards.
"""

import base64
import logging
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel

from code_review_pipeline.db import RunRecord, elapsed_ms, record_run
from code_review_pipeline.github_client import (
    GitHubApp,
    current_head_sha,
    fetch_pull_request,
    post_review,
    settings_from_env,
)
from code_review_pipeline.graph import run_review
from code_review_pipeline.models import ReviewPayload, ReviewReport
from code_review_pipeline.publisher import build_review
from code_review_pipeline.sandbox import DEFAULT_TEST_CMD

logger = logging.getLogger(__name__)

GIT_TIMEOUT_S = 120
AUTO_FIX_ENV = "AUTO_FIX"
TEST_CMD_ENV = "PR_TEST_CMD"


class PRJobError(Exception):
    """The PR could not be fetched or checked out."""


JobStatus = Literal["posted", "dry_run", "stale", "no_changes"]


class PRJobResult(BaseModel):
    """What happened to one PR, plus the report and the review (posted or not)."""

    status: JobStatus
    repo: str
    number: int
    head_sha: str
    report: ReviewReport
    review: ReviewPayload | None  # None if nothing was reviewed


def auto_fix_from_env() -> bool:
    """AUTO_FIX in .env: on unless set to false/0/no/off."""
    load_dotenv()
    return os.environ.get(AUTO_FIX_ENV, "true").strip().lower() not in {"false", "0", "no", "off"}


def pr_test_cmd_from_env() -> str:
    """PR_TEST_CMD in .env, else the default `python -m pytest -q`."""
    load_dotenv()
    return os.environ.get(TEST_CMD_ENV) or DEFAULT_TEST_CMD


def _git_env(token: str | None) -> dict[str, str]:
    """Environment for git: ignore the user's git config, never prompt, and pass the
    token as an HTTP header through env vars (not argv, which other processes can see)."""
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": os.environ.get("HOME", ""),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_TERMINAL_PROMPT": "0",
    }
    if token:
        basic = base64.b64encode(f"x-access-token:{token}".encode()).decode()
        env |= {
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
            "GIT_CONFIG_VALUE_0": f"AUTHORIZATION: basic {basic}",
        }
    return env


def _git(args: list[str], cwd: Path, env: dict[str, str]) -> str:
    try:
        done = subprocess.run(
            ["git", *args],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired as e:
        raise PRJobError(f"git {args[0]} timed out after {GIT_TIMEOUT_S} s") from e
    if done.returncode != 0:
        raise PRJobError(f"git {args[0]} failed: {done.stderr.strip()[-500:]}")
    return done.stdout.strip()


def checkout_pr(remote: str, number: int, expected_sha: str, dest: Path, token: str | None) -> None:
    """Fetch only the PR's head commit (refs/pull/N/head, which works for forks too) into
    ``dest`` and check it out. Raises PRJobError if the head moved since we read the diff."""
    env = _git_env(token)
    _git(["init", "-q"], dest, env)
    _git(["fetch", "-q", "--depth", "1", remote, f"refs/pull/{number}/head"], dest, env)
    fetched = _git(["rev-parse", "FETCH_HEAD"], dest, env)
    if fetched != expected_sha:
        raise PRJobError(f"PR head moved to {fetched[:7]} while preparing the review")
    _git(["checkout", "-q", "--detach", "FETCH_HEAD"], dest, env)


def review_pull_request(
    full_name: str,
    number: int,
    *,
    model: str | None = None,
    auto_fix: bool | None = None,
    test_cmd: str | None = None,
    dry_run: bool = False,
    expected_head_sha: str | None = None,
    app: GitHubApp | None = None,
) -> PRJobResult:
    """Review PR ``number`` of ``full_name`` ("owner/name") and post one review.

    auto_fix / test_cmd default to AUTO_FIX / PR_TEST_CMD from .env. With dry_run the
    review is built but not posted. With expected_head_sha (from a webhook), a PR that has
    moved on is skipped: the newer commit has its own job.
    """
    app = app or GitHubApp(settings_from_env())
    fix = auto_fix_from_env() if auto_fix is None else auto_fix
    cmd = test_cmd or pr_test_cmd_from_env()

    repo = app.repo(full_name)
    pr = fetch_pull_request(repo, number)
    where = f"{full_name}#{number} at {pr.head_sha[:7]}"

    def result(
        status: JobStatus, report: ReviewReport, review: ReviewPayload | None
    ) -> PRJobResult:
        return PRJobResult(
            status=status,
            repo=full_name,
            number=number,
            head_sha=pr.head_sha,
            report=report,
            review=review,
        )

    if expected_head_sha is not None and pr.head_sha != expected_head_sha:
        logger.info("Skipping %s: queued for %s", where, expected_head_sha[:7])
        return result("stale", ReviewReport(findings=[]), None)
    if not pr.diff.strip():
        logger.info("Nothing to review in %s (no text changes)", where)
        return result("no_changes", ReviewReport(findings=[]), None)

    logger.info("Reviewing %s (fix: %s)", where, "on" if fix else "off")
    with tempfile.TemporaryDirectory(prefix="crp-pr-") as tmp:
        checkout = Path(tmp)  # the analyzers read it; fixes are verified on copies of it
        remote = f"https://github.com/{full_name}.git"
        checkout_pr(remote, number, pr.head_sha, checkout, app.installation_token(full_name))
        started = time.monotonic()
        report = run_review(
            pr.diff,
            model=model,
            repo=checkout if fix else None,
            test_cmd=cmd,
            code_dir=checkout,
        )
    record_run(  # only if DATABASE_URL is set; never fails the job
        RunRecord(
            source="pr",
            target=f"{full_name}#{number}",
            head_sha=pr.head_sha,
            model=model,
            fix=fix,
            duration_ms=elapsed_ms(started),
        ),
        report,
    )

    review = build_review(report, pr.diff)
    if dry_run:
        return result("dry_run", report, review)
    if current_head_sha(repo, number) != pr.head_sha:
        logger.info("Not posting: %s has a newer commit; it will get its own review", where)
        return result("stale", report, review)
    post_review(repo, number, pr.head_sha, review)
    logger.info("Posted a review on %s: %d comment(s)", where, len(review.comments))
    return result("posted", report, review)
