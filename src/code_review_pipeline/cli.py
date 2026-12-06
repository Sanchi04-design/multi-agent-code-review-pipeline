"""Command line: `review [DIFF_FILE] [--model M] [--single | --min-confidence X]
[--fix --repo PATH [--test-cmd CMD]]`.

By default runs the Phase 2 graph (four specialists, aggregator, critic). `--single` runs
the Phase 1 security + logic reviewer instead, as a baseline. `--fix` also tries to fix
each accepted finding in the repo at PATH and checks each patch with the repo's tests in
the Docker sandbox. The report is printed as JSON.

stdout carries only the JSON report, so it can be piped or redirected. Logs and errors go
to stderr.
"""

import argparse
import logging
import os
import re
import sys
import time
from pathlib import Path

import openai
import psycopg
from github.GithubException import GithubException
from unidiff.errors import UnidiffParseError

from code_review_pipeline.code_index import index_repo
from code_review_pipeline.critic import MIN_CONFIDENCE
from code_review_pipeline.db import RunRecord, connect, database_url, elapsed_ms, record_run
from code_review_pipeline.gateway import LLMResponseError
from code_review_pipeline.graph import run_review
from code_review_pipeline.models import ReviewReport
from code_review_pipeline.pr_job import PRJobError, review_pull_request
from code_review_pipeline.reviewer import BASELINE, review_diff
from code_review_pipeline.sandbox import DEFAULT_TEST_CMD, SandboxError

# Errors we expect and report as one line. Anything else is a bug and keeps its traceback.
# openai.APIError is the base class of every LiteLLM API error (auth, rate limit, timeout...).
# SandboxError: Docker is missing or broken (not: the tests failed, which is a normal result).
KNOWN_ERRORS = (
    OSError, UnidiffParseError, LLMResponseError, ValueError, openai.APIError, SandboxError,
    GithubException, PRJobError,
)  # fmt: skip

# GitHub token shapes (ghs_ = App installation token, ghp_/gho_/ghu_/ghr_, github_pat_).
_GITHUB_TOKEN = re.compile(r"\b(gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})")


def _confidence(text: str) -> float:
    """argparse type for --min-confidence: a number from 0 to 1."""
    value = float(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be between 0 and 1, got {text}")
    return value


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="review",
        description="Review a unified diff with AI reviewers; print JSON findings.",
    )
    parser.add_argument(
        "diff_file",
        nargs="?",
        default="-",
        metavar="DIFF_FILE",
        help="path to a .diff file; omit or use '-' to read from stdin (e.g. git diff | review)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="LiteLLM model string; defaults to REVIEW_MODEL_DEV from .env",
    )
    parser.add_argument(
        "--single",
        action="store_true",
        help="run only the Phase 1 security + logic reviewer (baseline), not the graph",
    )
    parser.add_argument(
        "--min-confidence",
        type=_confidence,
        default=None,
        help=f"drop findings the critic scores below this (0-1, default {MIN_CONFIDENCE})",
    )
    parser.add_argument(
        "--fix",
        action="store_true",
        help="also write a fix for each finding and check it with the repo's tests (needs Docker)",
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=None,
        metavar="PATH",
        help="the checked-out repo the diff applies to (paths are relative to it): Ruff and "
        "Bandit hints for the reviewers, and where --fix verifies patches",
    )
    parser.add_argument(
        "--test-cmd",
        default=None,
        metavar="CMD",
        help=f"with --fix: test command run in the sandbox (default: {DEFAULT_TEST_CMD!r})",
    )
    args = parser.parse_args(argv)
    if args.single and args.min_confidence is not None:
        parser.error("--min-confidence needs the critic, so it can't be used with --single")
    if args.fix:
        if args.single:
            parser.error("--fix runs after the critic, so it can't be used with --single")
        if args.repo is None:
            parser.error("--fix needs --repo PATH")
    elif args.test_cmd is not None:
        parser.error("--test-cmd is only used with --fix")
    if args.repo is not None:
        if args.single:
            parser.error("--repo feeds the graph's analyzers, so it can't be used with --single")
        if not args.repo.is_dir():
            parser.error(f"--repo must be a directory: {args.repo}")
    return args


def _review(diff_text: str, args: argparse.Namespace) -> ReviewReport:
    if args.single:
        return ReviewReport(findings=review_diff(diff_text, BASELINE, args.model))
    min_confidence = MIN_CONFIDENCE if args.min_confidence is None else args.min_confidence
    started = time.monotonic()
    report = run_review(
        diff_text,
        model=args.model,
        min_confidence=min_confidence,
        repo=args.repo if args.fix else None,
        test_cmd=args.test_cmd or DEFAULT_TEST_CMD,
        code_dir=args.repo,
    )
    record_run(  # only if DATABASE_URL is set; never fails the review
        RunRecord(
            source="cli",
            target=str(args.repo.resolve()) if args.repo else args.diff_file,
            model=args.model,
            fix=args.fix,
            duration_ms=elapsed_ms(started),
        ),
        report,
    )
    return report


def redact(message: str) -> str:
    """Remove secrets from an error message, just in case a service echoes one."""
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        message = message.replace(key, "***")
    return _GITHUB_TOKEN.sub("***", message)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    try:
        if args.diff_file == "-":
            diff_text = sys.stdin.read()
        else:
            with open(args.diff_file, encoding="utf-8") as f:
                diff_text = f.read()

        if not diff_text.strip():
            print("note: empty diff, nothing to review", file=sys.stderr)
        report = _review(diff_text, args)
    except KNOWN_ERRORS as e:
        print(redact(f"error: {type(e).__name__}: {e}"), file=sys.stderr)
        return 1

    print(report.model_dump_json(indent=2))
    return 0


# --- review-pr --------------------------------------------------------------------------

_PR_URL = re.compile(r"^https://github\.com/([\w.-]+/[\w.-]+)/pull/(\d+)/?$")
_PR_SHORT = re.compile(r"^([\w.-]+/[\w.-]+)#(\d+)$")


def parse_pr_ref(text: str) -> tuple[str, int]:
    """'owner/repo#12' or 'https://github.com/owner/repo/pull/12' -> ('owner/repo', 12)."""
    match = _PR_SHORT.match(text.strip()) or _PR_URL.match(text.strip())
    if not match or int(match.group(2)) < 1:
        raise argparse.ArgumentTypeError(
            f"expected OWNER/REPO#N or a github.com pull request URL, got {text!r}"
        )
    return match.group(1), int(match.group(2))


def _parse_pr_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="review-pr",
        description="Review a GitHub pull request as the GitHub App and post one review.",
    )
    parser.add_argument("pr", type=parse_pr_ref, metavar="PR", help="OWNER/REPO#N or a PR URL")
    parser.add_argument("--model", default=None, help="LiteLLM model string")
    fix = parser.add_mutually_exclusive_group()
    fix.add_argument(
        "--fix",
        dest="auto_fix",
        action="store_true",
        default=None,
        help="write and verify fixes (default: AUTO_FIX in .env, on)",
    )
    fix.add_argument(
        "--no-fix", dest="auto_fix", action="store_false", help="review only, no fixes"
    )
    parser.add_argument(
        "--test-cmd",
        default=None,
        metavar="CMD",
        help="test command for the sandbox (default: PR_TEST_CMD in .env)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="build the review and print it, but don't post it"
    )
    return parser.parse_args(argv)  # fmt: skip


def pr_main(argv: list[str] | None = None) -> int:
    """Entry point of `review-pr`. Prints the job result as JSON on stdout."""
    args = _parse_pr_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    logging.getLogger("code_review_pipeline").setLevel(logging.INFO)  # progress on stderr
    full_name, number = args.pr
    try:
        result = review_pull_request(
            full_name,
            number,
            model=args.model,
            auto_fix=args.auto_fix,
            test_cmd=args.test_cmd,
            dry_run=args.dry_run,
        )
    except KNOWN_ERRORS as e:
        print(redact(f"error: {type(e).__name__}: {e}"), file=sys.stderr)
        return 1
    print(result.model_dump_json(indent=2))
    return 0


# --- index-repo -------------------------------------------------------------------------


def index_main(argv: list[str] | None = None) -> int:
    """Entry point of `index-repo PATH [--name KEY]`: build the repo's code index for RAG.

    Needs DATABASE_URL. Prints what was indexed as JSON on stdout.
    """
    parser = argparse.ArgumentParser(
        prog="index-repo",
        description="Index a repo's Python functions (embeddings in Postgres) for repo RAG.",
    )
    parser.add_argument("path", type=Path, help="the repo folder")
    parser.add_argument(
        "--name", help="the key the index is stored under (default: the folder's absolute path)"
    )
    args = parser.parse_args(argv)
    if not args.path.is_dir():
        parser.error(f"not a folder: {args.path}")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    logging.getLogger("code_review_pipeline").setLevel(logging.INFO)  # progress on stderr

    url = database_url()
    if url is None:
        print("error: DATABASE_URL is not set (see README, Storage)", file=sys.stderr)
        return 1
    try:
        with connect(url) as conn:
            stats = index_repo(conn, args.path, args.name)
    except (*KNOWN_ERRORS, psycopg.Error) as e:
        print(redact(f"error: {type(e).__name__}: {e}"), file=sys.stderr)
        return 1
    print(stats.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
