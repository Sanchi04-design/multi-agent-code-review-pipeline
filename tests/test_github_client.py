"""Tests for the GitHub client. PyGithub objects are fakes: no network, no real key."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from code_review_pipeline import github_client
from code_review_pipeline.diff_parser import parse_diff, visible_lines
from code_review_pipeline.github_client import (
    GitHubApp,
    GitHubSettings,
    current_head_sha,
    diff_from_files,
    fetch_pull_request,
    post_review,
    settings_from_env,
)
from code_review_pipeline.models import ReviewComment, ReviewPayload

FAKE_KEY = "-----BEGIN FAKE KEY-----\nnot-a-real-key\n-----END FAKE KEY-----\n"


def file(name: str, patch: str | None, status: str = "modified", previous: str | None = None):
    return SimpleNamespace(filename=name, patch=patch, status=status, previous_filename=previous)


MODIFIED = file("app/users.py", "@@ -1,2 +1,3 @@\n import os\n+import re\n x = 1")
ADDED = file("app/new.py", "@@ -0,0 +1,2 @@\n+a = 1\n+b = 2", status="added")
REMOVED = file("app/old.py", "@@ -1 +0,0 @@\n-gone = True", status="removed")
RENAMED = file(
    "app/after.py", "@@ -1 +1 @@\n-v = 1\n+v = 2", status="renamed", previous="app/before.py"
)
BINARY = file("logo.png", None, status="added")


# --- settings ---------------------------------------------------------------------------


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """A clean environment with a fake key file; the real .env is never read."""
    monkeypatch.setattr(github_client, "load_dotenv", lambda: None)
    key = tmp_path / "app.pem"
    key.write_text(FAKE_KEY)
    monkeypatch.setenv("GITHUB_APP_ID", "123456")
    monkeypatch.setenv("GITHUB_PRIVATE_KEY_PATH", str(key))
    return key


def test_settings_from_env(env: Path) -> None:
    assert settings_from_env() == GitHubSettings(app_id=123456, private_key_path=env)


@pytest.mark.parametrize("name", ["GITHUB_APP_ID", "GITHUB_PRIVATE_KEY_PATH"])
def test_missing_setting_is_named(env: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.delenv(name)
    with pytest.raises(ValueError, match=name):
        settings_from_env()


def test_non_numeric_app_id(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_APP_ID", "my-app")
    with pytest.raises(ValueError, match="numeric"):
        settings_from_env()


def test_missing_key_file(env: Path) -> None:
    env.unlink()
    with pytest.raises(ValueError, match="does not point to a file"):
        settings_from_env()


# --- App authentication -----------------------------------------------------------------


class FakeIntegration:
    def __init__(self, auth: Any) -> None:
        self.auth = auth
        self.calls: list[Any] = []
        FakeIntegration.last = self

    def get_repo_installation(self, owner: str, repo: str) -> SimpleNamespace:
        self.calls.append(("installation", owner, repo))
        return SimpleNamespace(id=42)

    def get_github_for_installation(self, installation_id: int) -> SimpleNamespace:
        self.calls.append(("github", installation_id))
        return SimpleNamespace(get_repo=lambda name: f"repo:{name}")

    def get_access_token(self, installation_id: int) -> SimpleNamespace:
        self.calls.append(("token", installation_id))
        return SimpleNamespace(token="ghs_fake")


@pytest.fixture
def fake_integration(monkeypatch: pytest.MonkeyPatch) -> type[FakeIntegration]:
    monkeypatch.setattr(github_client, "GithubIntegration", FakeIntegration)
    monkeypatch.setattr(
        github_client.Auth, "AppAuth", lambda app_id, key: {"app_id": app_id, "key": key}
    )
    return FakeIntegration


def test_app_signs_with_key_file_and_scopes_to_the_repo(env: Path, fake_integration) -> None:
    app = GitHubApp(settings_from_env())
    assert fake_integration.last.auth == {"app_id": 123456, "key": FAKE_KEY}
    assert app.repo("octo/demo") == "repo:octo/demo"
    assert app.installation_token("octo/demo") == "ghs_fake"
    assert fake_integration.last.calls == [
        ("installation", "octo", "demo"),
        ("github", 42),
        ("installation", "octo", "demo"),
        ("token", 42),
    ]


@pytest.mark.parametrize("bad", ["demo", "octo/", "/demo", "a/b/c"])
def test_bad_repo_name_is_rejected(env: Path, fake_integration, bad: str) -> None:
    with pytest.raises(ValueError, match="owner/name"):
        GitHubApp(settings_from_env()).repo(bad)


# --- reading a PR -----------------------------------------------------------------------


def test_diff_from_files_is_a_unified_diff_our_parser_reads() -> None:
    diff = diff_from_files([MODIFIED, ADDED, REMOVED, RENAMED, BINARY])
    files = parse_diff(diff)
    assert [f.path for f in files] == ["app/users.py", "app/new.py", "app/old.py", "app/after.py"]
    lines = visible_lines(files)
    assert lines["app/users.py"] == {1, 2, 3}
    assert lines["app/new.py"] == {1, 2}
    assert "--- /dev/null\n+++ b/app/new.py\n" in diff
    assert "--- a/app/old.py\n+++ /dev/null\n" in diff
    assert "--- a/app/before.py\n+++ b/app/after.py\n" in diff
    assert "logo.png" not in diff  # no patch from GitHub: skipped


def fake_repo(head_sha: str = "abc123") -> SimpleNamespace:
    log: dict[str, Any] = {}

    def create_review(**kwargs: Any) -> None:
        log["review"] = kwargs

    pr = SimpleNamespace(
        head=SimpleNamespace(sha=head_sha),
        get_files=lambda: iter([MODIFIED, BINARY]),
        create_review=create_review,
    )
    return SimpleNamespace(
        full_name="octo/demo",
        get_pull=lambda n: pr,
        get_commit=lambda sha: SimpleNamespace(sha=sha),
        log=log,
    )


def test_fetch_pull_request() -> None:
    snap = fetch_pull_request(fake_repo(), 7)
    assert (snap.repo, snap.number, snap.head_sha) == ("octo/demo", 7, "abc123")
    assert snap.diff == diff_from_files([MODIFIED])


def test_current_head_sha() -> None:
    assert current_head_sha(fake_repo(head_sha="def456"), 7) == "def456"


# --- posting a review -------------------------------------------------------------------


def test_post_review_comments_on_the_reviewed_commit() -> None:
    repo = fake_repo()
    payload = ReviewPayload(
        body="2 findings",
        comments=[
            ReviewComment(path="app/users.py", line=3, body="one line"),
            ReviewComment(path="app/users.py", line=3, start_line=1, body="three lines"),
        ],
    )
    post_review(repo, 7, "abc123", payload)
    review = repo.log["review"]
    assert review["commit"].sha == "abc123"
    assert review["event"] == "COMMENT"  # never APPROVE or REQUEST_CHANGES
    assert review["body"] == "2 findings"
    assert review["comments"] == [
        {"path": "app/users.py", "line": 3, "side": "RIGHT", "body": "one line"},
        {
            "path": "app/users.py",
            "line": 3,
            "side": "RIGHT",
            "body": "three lines",
            "start_line": 1,
            "start_side": "RIGHT",
        },
    ]


def test_comment_start_line_must_come_before_line() -> None:
    with pytest.raises(ValidationError, match="start_line"):
        ReviewComment(path="a.py", line=3, start_line=3, body="x")
