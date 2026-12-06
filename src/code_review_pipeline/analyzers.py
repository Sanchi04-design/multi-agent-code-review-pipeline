"""Deterministic analyzers, run in the sandbox: Ruff (lint) and Bandit (Python security).

Tools give ground truth, LLMs reason (design principle 1). Neither tool runs the code under
review, but they still run only inside the sandbox container, so nothing ever touches that
code outside it. Each returns ToolFinding models parsed from the tool's JSON output.
"""

import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from typing import Any

from code_review_pipeline.models import Severity, ToolFinding
from code_review_pipeline.sandbox import run_in_sandbox

ANALYZER_TIMEOUT_S = 60
_WORK = "/work/"  # where the repo copy is mounted in the container


class AnalyzerError(Exception):
    """The analyzer itself failed (crashed, bad config, unreadable output, timeout)."""


def python_files(repo: Path, paths: Iterable[str]) -> list[str]:
    """The paths that are existing .py files inside ``repo``, deduplicated, in order.

    Paths come from an untrusted diff, so anything absolute, with "..", starting with "-"
    (it would look like an option) or not a real file in the repo is dropped.
    """
    root = repo.resolve()
    keep: list[str] = []
    for path in dict.fromkeys(paths):
        p = PurePosixPath(path)
        if p.suffix != ".py" or p.is_absolute() or ".." in p.parts or path.startswith("-"):
            continue
        target = (root / path).resolve()
        if target.is_relative_to(root) and target.is_file():
            keep.append(path)
    return keep


def _relative(filename: str) -> str:
    for prefix in (_WORK, "./"):
        if filename.startswith(prefix):
            return filename[len(prefix) :]
    return filename


def _run_json(
    repo: Path, argv: list[str], ok_codes: set[int], tool: str, patch: str = ""
) -> object:
    result = run_in_sandbox(
        repo, argv, patch=patch, timeout_s=ANALYZER_TIMEOUT_S, merge_stderr=False
    )
    if result.patch_error is not None:
        raise AnalyzerError(f"patch did not apply for {tool}: {result.patch_error}")
    if result.timed_out:
        raise AnalyzerError(f"{tool} timed out after {ANALYZER_TIMEOUT_S} s")
    if result.exit_code not in ok_codes:
        detail = (result.stderr or result.stdout).strip()[-500:]
        raise AnalyzerError(f"{tool} failed (exit {result.exit_code}): {detail}")
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as e:
        raise AnalyzerError(f"{tool} printed something that is not JSON") from e


def run_ruff(repo: Path, files: list[str], patch: str = "") -> list[ToolFinding]:
    """Ruff on ``files`` (with ``patch`` applied) using the repo's own Ruff config."""
    if not files:
        return []
    argv = ["ruff", "check", "--output-format", "json", "--no-cache", "--exit-zero", "--", *files]
    items = _run_json(repo, argv, {0}, "ruff", patch)  # --exit-zero: issues don't change the code
    if not isinstance(items, list):
        raise AnalyzerError("ruff output is not a JSON list")
    try:
        return [_ruff_finding(item) for item in items]
    except (KeyError, TypeError, ValueError) as e:  # ValueError includes ValidationError
        raise AnalyzerError(f"unexpected ruff output: {e}") from e


def _ruff_finding(item: dict[str, Any]) -> ToolFinding:
    return ToolFinding(
        tool="ruff",
        rule=item.get("code") or "syntax",  # a syntax error has no rule code
        file=_relative(item["filename"]),
        line_start=item["location"]["row"],
        line_end=max(item["end_location"]["row"], item["location"]["row"]),
        severity="low",
        message=item["message"],
    )


_BANDIT_SEVERITY: dict[str, Severity] = {"LOW": "low", "MEDIUM": "medium", "HIGH": "high"}


def run_bandit(repo: Path, files: list[str], patch: str = "") -> list[ToolFinding]:
    """Bandit on ``files`` (with ``patch`` applied). Exit 1 = issues found. Its confidence
    goes in the message."""
    if not files:
        return []
    argv = ["bandit", "--format", "json", "--quiet", "--", *files]
    report = _run_json(repo, argv, {0, 1}, "bandit", patch)
    if not isinstance(report, dict):
        raise AnalyzerError("bandit output is not a JSON object")
    if report.get("errors"):
        raise AnalyzerError(f"bandit could not scan: {report['errors'][0]}")
    try:
        return [_bandit_finding(item) for item in report.get("results", [])]
    except (KeyError, TypeError, ValueError) as e:
        raise AnalyzerError(f"unexpected bandit output: {e}") from e


def _bandit_finding(item: dict[str, Any]) -> ToolFinding:
    lines = item.get("line_range") or [item["line_number"]]
    return ToolFinding(
        tool="bandit",
        rule=item["test_id"],
        file=_relative(item["filename"]),
        line_start=min(lines),
        line_end=max(lines),
        severity=_BANDIT_SEVERITY.get(item["issue_severity"], "medium"),
        message=f"{item['issue_text']} (confidence: {item['issue_confidence'].lower()})",
    )


def analyze_file(repo: Path, path: str, patch: str = "") -> list[ToolFinding] | None:
    """Bandit + Ruff on one file (with ``patch`` applied); None if it is not a Python file
    in the repo, so there is nothing to check."""
    files = python_files(repo, [path])
    if not files:
        return None
    return run_bandit(repo, files, patch) + run_ruff(repo, files, patch)


def new_problems(before: list[ToolFinding], after: list[ToolFinding]) -> list[ToolFinding]:
    """The problems in ``after`` that ``before`` didn't have.

    Compared by (tool, rule) counts, not line numbers, because a patch shifts lines: if the
    file had one B608 before and two after, one B608 is new.
    """
    remaining = Counter((f.tool, f.rule) for f in before)
    added: list[ToolFinding] = []
    for finding in after:
        key = (finding.tool, finding.rule)
        if remaining[key] > 0:
            remaining[key] -= 1
        else:
            added.append(finding)
    return added
