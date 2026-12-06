"""Opt-in: the demo repo's tests catch each seeded bug, and a correct fix makes them pass.

Run with: uv run pytest -m docker   (needs the code-review-sandbox image; no LLM calls)
This proves the Phase 3 exit check is fair: the tests fail on the bug, and passing them is
possible with a small fix to the bug's file.
"""

import pytest
from exit_check_cases import DEMO_REPO, DEMO_TEST_CMDS, SEEDED_BUGS, SeededBug
from test_sandbox_docker import pytestmark as docker_marks

from code_review_pipeline.fixer import make_diff
from code_review_pipeline.sandbox import run_tests

pytestmark = docker_marks

# Hand-written reference fixes: (old code, new code) in each bug's file.
REFERENCE_FIXES = {
    "sql_injection.diff": (
        "    query = f\"SELECT id, name, email FROM users WHERE email = '{email}'\"\n"
        "    cursor.execute(query)\n",
        '    cursor.execute("SELECT id, name, email FROM users WHERE email = ?", (email,))\n',
    ),
    "off_by_one.diff": (
        "    for i in range(start, end + 1):\n",
        "    for i in range(start, end):\n",
    ),
}


@pytest.mark.parametrize("bug", SEEDED_BUGS, ids=lambda b: b.diff_name)
def test_tests_fail_on_bug_and_pass_with_reference_fix(bug: SeededBug) -> None:
    test_cmd = DEMO_TEST_CMDS[bug.diff_name]
    before = run_tests(DEMO_REPO, test_cmd=test_cmd)
    assert not before.passed and before.exit_code == 1, before.output_tail

    text = (DEMO_REPO / bug.file).read_text()
    old, new = REFERENCE_FIXES[bug.diff_name]
    assert text.count(old) == 1
    patch = make_diff(bug.file, text, text.replace(old, new))
    after = run_tests(DEMO_REPO, patch, test_cmd)
    assert after.passed, after.output_tail
