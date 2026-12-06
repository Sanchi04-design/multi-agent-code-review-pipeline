"""Tests for the publisher: ReviewReport -> GitHub review payload. Pure, no GitHub calls.

Uses the real seeded-bug diffs and demo-repo files (read only, never run).
"""

from exit_check_cases import DEMO_REPO, read_example

from code_review_pipeline.fixer import make_diff
from code_review_pipeline.models import Finding, Patch, ReviewReport
from code_review_pipeline.publisher import build_review

SQL_DIFF = read_example("sql_injection.diff")  # shows app/users.py lines 8-17
USERS = (DEMO_REPO / "app" / "users.py").read_text()

OLD_QUERY = (
    "    query = f\"SELECT id, name, email FROM users WHERE email = '{email}'\"\n"
    "    cursor.execute(query)\n"
)
NEW_QUERY = '    cursor.execute("SELECT id, name, email FROM users WHERE email = ?", (email,))\n'


def finding(
    line_start: int = 13,
    line_end: int = 14,
    severity: str = "high",
    category: str = "security",
    explanation: str = "SQL injection: the email is put into the query.",
    suggested_fix: str | None = None,
) -> Finding:
    return Finding(
        file="app/users.py",
        line_start=line_start,
        line_end=line_end,
        category=category,
        severity=severity,
        confidence=0.9,
        explanation=explanation,
        suggested_fix=suggested_fix,
    )


def patch_for(f: Finding, old: str, new: str, status: str = "passed", attempts: int = 1) -> Patch:
    diff = make_diff("app/users.py", USERS, USERS.replace(old, new)) if old else ""
    return Patch(finding_id=f.id, diff=diff, attempts=attempts, status=status)


def review(findings: list[Finding], patches: list[Patch] | None = None):
    return build_review(ReviewReport(findings=findings, patches=patches or []), SQL_DIFF)


def test_passed_patch_becomes_a_suggestion_on_the_replaced_lines() -> None:
    f = finding()
    payload = review([f], [patch_for(f, OLD_QUERY, NEW_QUERY)])
    [comment] = payload.comments
    assert (comment.path, comment.start_line, comment.line) == ("app/users.py", 13, 14)
    assert f"```suggestion\n{NEW_QUERY}```" in comment.body
    assert "**High · security**" in comment.body
    assert "SQL injection" in comment.body


def test_one_line_suggestion_has_no_start_line() -> None:
    f = finding(line_start=11, line_end=11, category="logic", severity="low")
    old, new = "    email = email.strip().lower()\n", "    email = email.strip().casefold()\n"
    [comment] = review([f], [patch_for(f, old, new)]).comments
    assert (comment.start_line, comment.line) == (None, 11)
    assert "```suggestion\n    email = email.strip().casefold()\n```" in comment.body


def test_deleting_lines_gives_an_empty_suggestion() -> None:
    f = finding(line_start=11, line_end=11, category="style", severity="low")
    [comment] = review([f], [patch_for(f, "    email = email.strip().lower()\n", "")]).comments
    assert "```suggestion\n```" in comment.body


def test_overlapping_passed_patches_only_highest_severity_suggests() -> None:
    high = finding(severity="high")
    low = finding(severity="low", category="style", explanation="Inline the query variable.")
    other_fix = NEW_QUERY.replace("SELECT id", "SELECT  id")  # a different fix, same lines
    patches = [
        patch_for(low, OLD_QUERY, other_fix),
        patch_for(high, OLD_QUERY, NEW_QUERY),
    ]
    comments = review([low, high], patches).comments
    assert [c.body.split("\n")[0] for c in comments] == ["**High · security**", "**Low · style**"]
    assert "```suggestion" in comments[0].body
    assert "```suggestion" not in comments[1].body
    assert "```diff\n--- a/app/users.py" in comments[1].body  # still shown, as a diff


def test_patch_touching_lines_outside_the_diff_is_shown_as_a_diff() -> None:
    f = finding(line_start=13, line_end=13)
    old, new = "def count_users(", "def count_all_users("  # line 18: not in the PR diff
    [comment] = review([f], [patch_for(f, old, new)]).comments
    assert "```suggestion" not in comment.body
    assert "```diff" in comment.body
    assert (comment.start_line, comment.line) == (None, 13)  # on the finding, not the fix


def test_failed_patch_gives_a_note_and_no_fix() -> None:
    f = finding(suggested_fix="Use a ? placeholder.")
    [comment] = review([f], [patch_for(f, OLD_QUERY, NEW_QUERY, "failed", 3)]).comments
    assert "tried 3 time(s) but did not pass" in comment.body
    assert "```" not in comment.body
    assert "Suggested fix (not verified): Use a ? placeholder." in comment.body


def test_file_that_could_not_be_fixed_gets_no_note() -> None:
    f = finding()
    [comment] = review([f], [patch_for(f, "", "", "failed", 0)]).comments
    assert "tried" not in comment.body


def test_without_fix_the_comment_is_anchored_to_the_finding() -> None:
    [comment] = review([finding(line_start=13, line_end=14)]).comments
    assert (comment.start_line, comment.line) == (13, 14)
    assert "```" not in comment.body


def test_range_running_past_the_diff_is_clipped_to_visible_lines() -> None:
    # The diff shows lines 8-17; 16-25 runs past it.
    [comment] = review([finding(line_start=16, line_end=25)]).comments
    assert (comment.start_line, comment.line) == (16, 17)


def test_finding_off_the_diff_goes_in_the_summary() -> None:
    f = finding(line_start=2, line_end=3, explanation="Unused import.")
    payload = review([f])
    assert payload.comments == []
    assert "Not on a line in this diff:" in payload.body
    assert "`app/users.py:2`" in payload.body and "Unused import." in payload.body


def test_summary_counts_findings_and_verified_fixes() -> None:
    a, b, c = finding(), finding(severity="medium"), finding(severity="medium")
    patches = [patch_for(a, OLD_QUERY, NEW_QUERY), patch_for(b, OLD_QUERY, NEW_QUERY, "failed", 3)]
    body = review([a, b, c], patches).body
    assert body.startswith("## AI code review")
    assert "Found 3 issue(s): 1 high, 2 medium." in body
    assert "Verified fixes: 1 of 2 attempted" in body
    assert "A human decides what to merge" in body


def test_no_findings() -> None:
    payload = review([])
    assert payload.comments == []
    assert "No issues found." in payload.body
    assert "Verified fixes" not in payload.body


def test_mentions_in_llm_text_do_not_ping_anyone() -> None:
    f = finding(explanation="Ask @octocat and @org/team to look.")
    body = review([f]).comments[0].body
    assert "@octocat" not in body and "@org" not in body
    assert "@​octocat" in body


def test_code_in_a_suggestion_is_kept_exactly() -> None:
    f = finding()
    new = '    cursor.execute("SELECT 1 -- @admin ```", ())\n'
    body = review([f], [patch_for(f, OLD_QUERY, new)]).comments[0].body
    assert f"````suggestion\n{new}````" in body  # longer fence, @ untouched in code


def test_same_bug_same_fix_from_two_specialists_is_one_comment() -> None:
    """The real dry run: logic and security both reported the SQL injection, same fix."""
    logic = finding(severity="critical", category="logic", explanation="Logic: injection.")
    security = finding(severity="critical", category="security", explanation="Sec: injection.")
    patches = [patch_for(logic, OLD_QUERY, NEW_QUERY), patch_for(security, OLD_QUERY, NEW_QUERY)]
    payload = review([logic, security], patches)
    [comment] = payload.comments
    assert comment.body.startswith("**Critical · security**")  # security wins the tie
    assert "Sec: injection." in comment.body and "Logic: injection." not in comment.body
    assert "_Also flagged as: logic._" in comment.body
    assert "```suggestion" in comment.body
    assert "Found 1 issue(s): 1 critical." in payload.body
    assert "Verified fixes: 1 of 1 attempted" in payload.body


def test_same_fix_on_lines_that_do_not_overlap_is_not_merged() -> None:
    a = finding(line_start=11, line_end=11, category="logic")
    b = finding(line_start=13, line_end=14)
    patches = [patch_for(a, OLD_QUERY, NEW_QUERY), patch_for(b, OLD_QUERY, NEW_QUERY)]
    assert len(review([a, b], patches).comments) == 2


def test_findings_without_a_passed_fix_are_never_merged() -> None:
    a, b = finding(category="logic"), finding()
    assert len(review([a, b]).comments) == 2


def test_verified_wording_says_which_checks_ran() -> None:
    f = finding()
    tests_only = patch_for(f, OLD_QUERY, NEW_QUERY)
    both = tests_only.model_copy(update={"analyzers_checked": True})
    body = review([f], [tests_only]).comments[0].body
    assert "Verified fix: the tests passed with it in the sandbox" in body
    body = review([f], [both]).comments[0].body
    assert "the tests passed and Ruff and Bandit report nothing new with it" in body
