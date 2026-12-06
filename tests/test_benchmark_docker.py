"""Every benchmark case behaves as labelled, with its tests run in the Docker sandbox.
Opt-in: uv run pytest -m docker (needs Docker and the code-review-sandbox image).

Bug case: the tests FAIL on repo/ and PASS with fix.diff (detection-only bugs: pass both
ways). Clean case: the tests pass.
"""

import pytest

from code_review_pipeline.benchmark import Case, load_cases
from code_review_pipeline.sandbox import run_tests

pytestmark = pytest.mark.docker

CASES = load_cases()


@pytest.mark.parametrize("case", [c for c in CASES if c.kind == "bug"], ids=lambda c: c.name)
def test_bug_case_fails_then_passes_with_the_fix(case: Case) -> None:
    before = run_tests(case.repo, test_cmd=case.test_cmd)
    assert not before.timed_out, before.output_tail
    assert before.passed is not case.tests_catch_bug, before.output_tail
    assert case.fix_diff is not None
    fixed = run_tests(case.repo, case.fix_diff, test_cmd=case.test_cmd)
    assert fixed.passed, fixed.output_tail


@pytest.mark.parametrize("case", [c for c in CASES if c.kind == "clean"], ids=lambda c: c.name)
def test_clean_case_passes(case: Case) -> None:
    result = run_tests(case.repo, test_cmd=case.test_cmd)
    assert result.passed, result.output_tail
