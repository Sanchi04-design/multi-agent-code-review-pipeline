"""Free checks that the exit-check example diffs are intact. No LLM calls."""

import pytest
from exit_check_cases import (
    CLEAN_DIFFS,
    SEEDED_BUGS,
    SeededBug,
    false_positives,
    read_example,
)

from code_review_pipeline.diff_parser import parse_diff, visible_lines
from code_review_pipeline.models import Finding


@pytest.mark.parametrize("bug", SEEDED_BUGS, ids=lambda b: b.diff_name)
def test_seeded_bug_lines_are_added_lines(bug: SeededBug) -> None:
    files = parse_diff(read_example(bug.diff_name))
    assert [f.path for f in files] == [bug.file]
    added = {line.target_line_no for hunk in files[0] for line in hunk if line.is_added}
    assert bug.lines <= added


@pytest.mark.parametrize("name", CLEAN_DIFFS)
def test_clean_diffs_are_reviewable(name: str) -> None:
    files = parse_diff(read_example(name))
    assert len(files) == 1
    assert any(visible_lines(files).values())


def _finding(file: str, line: int, category: str) -> Finding:
    return Finding(
        file=file,
        line_start=line,
        line_end=line,
        category=category,
        severity="medium",
        confidence=0.9,
        explanation="x",
    )


def test_false_positive_counting() -> None:
    sql = SEEDED_BUGS[0]  # sql_injection.diff: security on app/users.py lines 13-14
    hit = _finding(sql.file, 13, "security")
    wrong_line = _finding(sql.file, 11, "security")
    style = _finding(sql.file, 11, "style")  # ignored: not comparable with the baseline
    assert false_positives([hit, wrong_line, style], sql.diff_name) == [wrong_line]
    # On a clean diff every security/logic finding is a false positive.
    logic = _finding("app/stats.py", 8, "logic")
    assert false_positives([logic, style], "clean_pairwise_loop.diff") == [logic]
