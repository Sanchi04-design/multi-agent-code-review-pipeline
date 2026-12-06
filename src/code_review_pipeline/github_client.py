"""GitHub access as a GitHub App, through PyGithub.

A GitHub App proves who it is with its private key: PyGithub signs a short-lived JWT with
the key and swaps it for an *installation token*, which lasts an hour and works only on the
repos the App is installed on. We never print or log the key or a token.

Three jobs: read a PR (head SHA + unified diff), post one review, and hand out an
installation token (pr_job uses it to fetch the PR's head commit).
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from github import Auth, GithubIntegration
from github.File import File
from github.PullRequest import ReviewComment as GitHubReviewComment
from github.Repository import Repository
from pydantic import BaseModel, Field

from code_review_pipeline.models import PullRequestSnapshot, ReviewPayload

APP_ID_ENV = "GITHUB_APP_ID"
PRIVATE_KEY_PATH_ENV = "GITHUB_PRIVATE_KEY_PATH"


class GitHubSettings(BaseModel):
    app_id: int = Field(ge=1)
    private_key_path: Path


def settings_from_env() -> GitHubSettings:
    """Read the App id and private-key path from .env / the environment."""
    load_dotenv()
    missing = [name for name in (APP_ID_ENV, PRIVATE_KEY_PATH_ENV) if not os.environ.get(name)]
    if missing:
        raise ValueError(f"set {' and '.join(missing)} in .env (see .env.example)")
    raw_id = os.environ[APP_ID_ENV]
    if not raw_id.isdigit():
        raise ValueError(f"{APP_ID_ENV} must be the App's numeric id, got {raw_id!r}")
    key_path = Path(os.environ[PRIVATE_KEY_PATH_ENV]).expanduser()
    if not key_path.is_file():
        raise ValueError(f"{PRIVATE_KEY_PATH_ENV} does not point to a file: {key_path}")
    return GitHubSettings(app_id=int(raw_id), private_key_path=key_path)


def _split_repo(full_name: str) -> tuple[str, str]:
    owner, sep, name = full_name.partition("/")
    if not sep or not owner or not name or "/" in name:
        raise ValueError(f"repository must look like 'owner/name', got {full_name!r}")
    return owner, name


class GitHubApp:
    """The App, authenticated with its private key. Every call is scoped to one repo."""

    def __init__(self, settings: GitHubSettings) -> None:
        key = settings.private_key_path.read_text()
        self._integration = GithubIntegration(auth=Auth.AppAuth(settings.app_id, key))

    def _installation_id(self, full_name: str) -> int:
        owner, name = _split_repo(full_name)
        return self._integration.get_repo_installation(owner, name).id

    def repo(self, full_name: str) -> Repository:
        """The repository, accessed with this App's installation token."""
        gh = self._integration.get_github_for_installation(self._installation_id(full_name))
        return gh.get_repo(full_name)

    def installation_token(self, full_name: str) -> str:
        """A token for this repo's installation (valid ~1 hour). Never print or log it."""
        return self._integration.get_access_token(self._installation_id(full_name)).token


def _file_diff(f: File) -> str | None:
    """One file's part of a unified diff, or None if GitHub sent no patch (binary/huge)."""
    if not f.patch:
        return None
    old = f.previous_filename or f.filename
    source = "/dev/null" if f.status == "added" else f"a/{old}"
    target = "/dev/null" if f.status == "removed" else f"b/{f.filename}"
    # Plain ---/+++ headers: a "diff --git" line would also need file modes we don't know.
    header = f"--- {source}\n+++ {target}\n"
    return header + f.patch.rstrip("\n") + "\n"


def diff_from_files(files: list[File]) -> str:
    """Build the PR's unified diff from its changed files (GitHub gives each file's hunks)."""
    return "".join(part for part in map(_file_diff, files) if part is not None)


def fetch_pull_request(repo: Repository, number: int) -> PullRequestSnapshot:
    pr = repo.get_pull(number)
    return PullRequestSnapshot(
        repo=repo.full_name,
        number=number,
        head_sha=pr.head.sha,
        diff=diff_from_files(list(pr.get_files())),
    )


def current_head_sha(repo: Repository, number: int) -> str:
    """The PR's head commit right now (to skip posting if someone pushed meanwhile)."""
    return repo.get_pull(number).head.sha


def _to_github(payload: ReviewPayload) -> list[GitHubReviewComment]:
    comments: list[GitHubReviewComment] = []
    for c in payload.comments:
        comment: GitHubReviewComment = {
            "path": c.path,
            "line": c.line,
            "side": "RIGHT",
            "body": c.body,
        }
        if c.start_line is not None:
            comment["start_line"] = c.start_line
            comment["start_side"] = "RIGHT"
        comments.append(comment)
    return comments


def post_review(repo: Repository, number: int, head_sha: str, payload: ReviewPayload) -> None:
    """Post one review on the reviewed commit. Event COMMENT: it never approves or blocks."""
    repo.get_pull(number).create_review(
        commit=repo.get_commit(head_sha),
        body=payload.body,
        event="COMMENT",
        comments=_to_github(payload),
    )
