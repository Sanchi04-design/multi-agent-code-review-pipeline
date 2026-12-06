"""Phase 1 exit check: real Gemini calls on seeded bugs. Excluded from normal runs.

Run with: uv run pytest -m live -k exit_check -s
Makes three calls to the model in REVIEW_MODEL_EXIT_CHECK (two seeded bugs + one clean diff).
"""

import os

import pytest
from dotenv import load_dotenv
from exit_check_cases import CLEAN_DIFF, SEEDED_BUGS, SeededBug, is_hit, read_example

from code_review_pipeline.models import Finding, ReviewReport
from code_review_pipeline.reviewer import review_diff

load_dotenv()
EXIT_CHECK_MODEL = os.environ.get("REVIEW_MODEL_EXIT_CHECK")

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.environ.get("GEMINI_API_KEY"), reason="GEMINI_API_KEY not set"),
    pytest.mark.skipif(not EXIT_CHECK_MODEL, reason="REVIEW_MODEL_EXIT_CHECK not set"),
]


def _review(diff_name: str) -> list[Finding]:
    findings = review_diff(read_example(diff_name), model=EXIT_CHECK_MODEL)
    print(f"\n--- {diff_name} ({EXIT_CHECK_MODEL})")
    print(ReviewReport(findings=findings).model_dump_json(indent=2))
    return findings


@pytest.mark.parametrize("bug", SEEDED_BUGS, ids=lambda b: b.diff_name)
def test_exit_check_catches_seeded_bug(bug: SeededBug) -> None:
    findings = _review(bug.diff_name)
    hits = [f for f in findings if is_hit(f, bug)]
    assert hits, f"no {bug.category} finding on {bug.file} lines {sorted(bug.lines)}"


def test_exit_check_clean_diff_has_no_security_or_logic_findings() -> None:
    findings = _review(CLEAN_DIFF)
    flagged = [f for f in findings if f.category in ("security", "logic")]
    assert flagged == [], "false positive(s) on a correct change"
