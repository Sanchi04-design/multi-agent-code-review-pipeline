"""Phase 4 exit check: read back the reviews the running pipeline posted on real PRs.

Excluded from normal runs. Run after the checklist in the README:
    uv run pytest -m live -k phase4 -s
Needs in .env: GITHUB_APP_ID, GITHUB_PRIVATE_KEY_PATH, and
    PHASE4_REPO=owner/name   PHASE4_SQL_PR=1   PHASE4_OFF_BY_ONE_PR=2
It only READS from GitHub (as the App) and makes no LLM calls. The bad-signature check also
needs the webhook server running (WEBHOOK_URL, default http://localhost:8000/webhook).

Passes if:
  (a) each PR has an AI review on its current head commit, posted by the App (a bot),
      with an inline comment on the seeded bug's lines holding a suggestion block,
      and a summary that counts verified fixes;
  (b) the SQL-injection PR got a fresh review after a new push (reviews on 2+ commits);
  (c) the webhook answers 401 to a request with a bad signature.
"""

import os

import httpx
import pytest
from dotenv import load_dotenv
from exit_check_cases import SEEDED_BUGS, SeededBug

from code_review_pipeline.github_client import GitHubApp, settings_from_env

load_dotenv()
REPO = os.environ.get("PHASE4_REPO", "")
WEBHOOK_URL = os.environ.get("WEBHOOK_URL", "http://localhost:8000/webhook")
PR_ENV = {"sql_injection.diff": "PHASE4_SQL_PR", "off_by_one.diff": "PHASE4_OFF_BY_ONE_PR"}

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.environ.get("GITHUB_APP_ID"), reason="GITHUB_APP_ID not set"),
    pytest.mark.skipif(
        not (REPO and all(os.environ.get(name) for name in PR_ENV.values())),
        reason="set PHASE4_REPO, PHASE4_SQL_PR and PHASE4_OFF_BY_ONE_PR in .env",
    ),
]


def _pull(bug: SeededBug):  # -> github.PullRequest.PullRequest
    repo = GitHubApp(settings_from_env()).repo(REPO)
    return repo.get_pull(int(os.environ[PR_ENV[bug.diff_name]]))


def _ai_reviews(pr) -> list:  # newest last
    return [r for r in pr.get_reviews() if (r.body or "").startswith("## AI code review")]


@pytest.mark.parametrize("bug", SEEDED_BUGS, ids=lambda b: b.diff_name)
def test_phase4_pr_has_a_verified_review(bug: SeededBug) -> None:
    pr = _pull(bug)
    head = pr.head.sha
    on_head = [r for r in _ai_reviews(pr) if r.commit_id == head]
    assert on_head, f"no AI review on PR #{pr.number}'s head commit {head[:7]}"
    review = on_head[-1]
    print(f"\n=== {REPO}#{pr.number} at {head[:7]} by {review.user.login}\n{review.body}")
    assert review.user.type == "Bot", "the review should come from the App"
    assert "Verified fixes:" in review.body

    comments = [c for c in pr.get_review_comments() if c.pull_request_review_id == review.id]
    for c in comments:
        print(f"--- {c.path}:{c.start_line or c.line}-{c.line}\n{c.body}")
    on_bug = [
        c
        for c in comments
        if c.path == bug.file and any((c.start_line or c.line) <= n <= c.line for n in bug.lines)
    ]
    assert on_bug, f"no inline comment on {bug.file} lines {sorted(bug.lines)}"
    assert any("```suggestion" in c.body for c in on_bug), "no suggestion block on the bug"


def test_phase4_new_push_got_a_fresh_review() -> None:
    pr = _pull(SEEDED_BUGS[0])
    commits = {r.commit_id for r in _ai_reviews(pr)}
    assert len(commits) >= 2, "push a new commit to the sql-injection PR (see README)"


def test_phase4_bad_signature_is_rejected() -> None:
    try:
        response = httpx.post(
            WEBHOOK_URL,
            content=b'{"zen": "hi"}',
            headers={"X-GitHub-Event": "ping", "X-Hub-Signature-256": "sha256=" + "0" * 64},
            timeout=5,
        )
    except httpx.ConnectError:
        pytest.skip(f"webhook server not running at {WEBHOOK_URL}")
    assert response.status_code == 401
