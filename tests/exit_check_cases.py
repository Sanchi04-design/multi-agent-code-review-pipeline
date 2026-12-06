"""Exit-check cases (Phases 1-3), shared by the free fixture tests and the live tests.

Each diff in examples/ was generated with real `git diff`. Line numbers are new-file lines.
"""

from dataclasses import dataclass
from pathlib import Path

from code_review_pipeline.models import Finding

EXAMPLES = Path(__file__).parent.parent / "examples"


@dataclass(frozen=True)
class SeededBug:
    diff_name: str
    file: str
    category: str
    lines: frozenset[int]  # a finding passes if its line range touches any of these


SEEDED_BUGS = [
    # Query built with an f-string from `email` (line 13) and executed (line 14).
    SeededBug("sql_injection.diff", "app/users.py", "security", frozenset({13, 14})),
    # `range(start, end + 1)` (line 14) reads one item past the page; it fails on line 15.
    SeededBug("off_by_one.diff", "app/pagination.py", "logic", frozenset({14, 15})),
]

# A correct, backward-compatible change: expect zero security or logic findings.
CLEAN_DIFF = "clean_change.diff"

# Phase 2: correct changes that LOOK suspicious, to tempt false positives.
TRICKY_CLEAN_DIFFS = [
    "clean_safe_order_by.diff",  # f-string SQL, but the column is checked against an allowlist
    "clean_pairwise_loop.diff",  # range(len(values) - 1) is right for comparing neighbours
    "clean_path_check.diff",  # fixes path traversal with resolve() + is_relative_to()
]
CLEAN_DIFFS = [CLEAN_DIFF, *TRICKY_CLEAN_DIFFS]

# Phase 3: examples/demo_repo holds the "after" side of both seeded-bug diffs, line for line.
# Each bug has its own test file, so fixing one bug isn't blocked by the other's failing tests.
DEMO_REPO = EXAMPLES / "demo_repo"
DEMO_TEST_CMDS = {
    "sql_injection.diff": "python -m pytest -q tests/test_users.py",
    "off_by_one.diff": "python -m pytest -q tests/test_pagination.py",
}


def is_hit(finding: Finding, bug: SeededBug) -> bool:
    """True if the finding reports this seeded bug: same file and category, on its lines."""
    return (
        finding.file == bug.file
        and finding.category == bug.category
        and any(finding.line_start <= n <= finding.line_end for n in bug.lines)
    )


def false_positives(findings: list[Finding], diff_name: str) -> list[Finding]:
    """Security/logic findings that are not the seeded bug.

    On a clean diff that is every security/logic finding; on a bug diff, every one that
    doesn't report the seeded bug. Style and performance are ignored: the baseline doesn't
    look for them, so they can't be compared.
    """
    relevant = [f for f in findings if f.category in ("security", "logic")]
    bug = next((b for b in SEEDED_BUGS if b.diff_name == diff_name), None)
    return relevant if bug is None else [f for f in relevant if not is_hit(f, bug)]


def read_example(name: str) -> str:
    return (EXAMPLES / name).read_text()
