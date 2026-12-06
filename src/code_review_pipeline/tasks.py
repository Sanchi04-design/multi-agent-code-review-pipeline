"""The job queue: Celery with Redis.

The webhook must answer GitHub within 10 seconds, but a review takes a minute or more. So the
webhook only *enqueues* a job (a message in Redis) and answers at once; a separate worker
process takes jobs off the queue and runs them:

    uv run celery -A code_review_pipeline.tasks worker --loglevel=info --concurrency=1

One job per PR head commit: GitHub can deliver the same event twice, so a Redis key per
(repo, PR, head SHA) is claimed before enqueueing and kept for 24 hours.
"""

import logging
import os

import redis
from celery import Celery
from dotenv import load_dotenv

from code_review_pipeline.pr_job import review_pull_request

logger = logging.getLogger(__name__)

load_dotenv()
REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
DEDUPE_TTL_S = 24 * 60 * 60
JOB_TIME_LIMIT_S = 30 * 60  # a stuck job is killed after 30 minutes

celery_app = Celery("code_review_pipeline", broker=REDIS_URL)
celery_app.conf.update(
    task_time_limit=JOB_TIME_LIMIT_S,
    worker_prefetch_multiplier=1,  # take one job at a time; reviews are long
    broker_connection_retry_on_startup=True,
)


@celery_app.task(name="review_pr")
def review_pr(full_name: str, number: int, head_sha: str) -> str:
    """Review one PR head commit. No retries: a retry could post the same review twice."""
    result = review_pull_request(full_name, number, expected_head_sha=head_sha)
    return result.status


def _redis() -> redis.Redis:
    return redis.Redis.from_url(REDIS_URL)


def enqueue_review(full_name: str, number: int, head_sha: str) -> bool:
    """Queue a review of this head commit. False if it was already queued (duplicate)."""
    key = f"crp:review:{full_name}#{number}@{head_sha}"
    if not _redis().set(key, "queued", nx=True, ex=DEDUPE_TTL_S):
        logger.info("Already queued: %s#%d at %s", full_name, number, head_sha[:7])
        return False
    review_pr.delay(full_name, number, head_sha)
    return True
