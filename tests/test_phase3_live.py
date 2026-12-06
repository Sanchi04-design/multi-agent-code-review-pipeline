"""Phase 3 exit check: review + fix + verify on the demo repo, with real Gemini calls.

Excluded from normal runs. Run with: uv run pytest -m live -k phase3 -s
Needs Docker and the code-review-sandbox image, plus GEMINI_API_KEY and
REVIEW_MODEL_EXIT_CHECK in .env.

For each seeded bug (SQL injection, off-by-one) in examples/demo_repo:
  (a) the bug's tests fail before any fix (in the sandbox),
  (b) the pipeline finds the bug and its patch is ``passed``, touching only the bug's file,
  (c) re-running the tests on a fresh copy of the repo with that patch passes,
  (d) the demo repo itself is left unchanged.

Calls per bug: up to 5 for the review, plus up to 3 per accepted finding for fixes
(other findings, e.g. style, are fixed too). Roughly 10-25 calls in total.
"""

import os

import pytest
from dotenv import load_dotenv
from exit_check_cases import DEMO_REPO, DEMO_TEST_CMDS, SEEDED_BUGS, SeededBug, is_hit, read_example
from test_sandbox_docker import _image_available

from code_review_pipeline.diff_parser import parse_diff
from code_review_pipeline.graph import run_review
from code_review_pipeline.sandbox import SANDBOX_IMAGE, run_tests

load_dotenv()
MODEL = os.environ.get("REVIEW_MODEL_EXIT_CHECK")

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.environ.get("GEMINI_API_KEY"), reason="GEMINI_API_KEY not set"),
    pytest.mark.skipif(not MODEL, reason="REVIEW_MODEL_EXIT_CHECK not set"),
    pytest.mark.skipif(not _image_available(), reason=f"docker or image {SANDBOX_IMAGE} missing"),
]


def _snapshot() -> dict[str, str]:
    return {str(p.relative_to(DEMO_REPO)): p.read_text() for p in DEMO_REPO.rglob("*.py")}


@pytest.mark.parametrize("bug", SEEDED_BUGS, ids=lambda b: b.diff_name)
def test_phase3_fix_and_verify(bug: SeededBug) -> None:
    test_cmd = DEMO_TEST_CMDS[bug.diff_name]
    original = _snapshot()

    # (a) The tests catch the bug.
    before = run_tests(DEMO_REPO, test_cmd=test_cmd)
    print(f"\n=== {bug.diff_name} ({MODEL})\n  before: exit {before.exit_code}")
    assert not before.passed, "the demo repo's tests should fail on the seeded bug"

    report = run_review(read_example(bug.diff_name), model=MODEL, repo=DEMO_REPO, test_cmd=test_cmd)
    patches = {p.finding_id: p for p in report.patches}
    for f in report.findings:
        p = patches[f.id]
        print(f"  {f.category:11} {f.file}:{f.line_start}-{f.line_end}  ->  {p.status} "
              f"after {p.attempts} attempt(s)")  # fmt: skip

    # (b) The bug was found and fixed, and every finding got a patch entry.
    assert len(report.patches) == len(report.findings)
    hits = [f for f in report.findings if is_hit(f, bug)]
    assert hits, "the seeded bug was not found"
    passed = [patches[f.id] for f in hits if patches[f.id].status == "passed"]
    assert passed, "no passing patch for the seeded bug"
    patch = passed[0]
    print(f"  patch for the seeded bug:\n{patch.diff}")
    assert [f.path for f in parse_diff(patch.diff)] == [bug.file]

    # (c) Independent re-check: a fresh sandbox run with only this patch.
    after = run_tests(DEMO_REPO, patch.diff, test_cmd)
    assert after.passed, after.output_tail

    # (d) Fixes are tried on copies; the repo on disk is untouched.
    assert _snapshot() == original
