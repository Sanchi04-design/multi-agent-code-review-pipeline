"""Tests for the aggregator's dedupe. Pure function: no LLM, no mocks."""

from code_review_pipeline.aggregator import dedupe
from code_review_pipeline.models import Finding


def finding(
    start: int,
    end: int | None = None,
    *,
    file: str = "app/db.py",
    category: str = "security",
    severity: str = "medium",
    explanation: str = "SQL injection.",
) -> Finding:
    return Finding(
        file=file,
        line_start=start,
        line_end=start if end is None else end,
        category=category,
        severity=severity,
        confidence=0.7,
        explanation=explanation,
    )


def test_empty_list() -> None:
    assert dedupe([]) == []


def test_distinct_findings_are_all_kept() -> None:
    findings = [
        finding(10),
        finding(10, file="app/other.py"),  # other file
        finding(20),  # same file, lines far apart
    ]
    assert len(dedupe(findings)) == 3


def test_overlapping_same_category_keeps_longest_explanation() -> None:
    short = finding(10, 12, explanation="SQL injection.")
    long = finding(11, 13, explanation="User input is formatted into the SQL string: injection.")
    result = dedupe([short, long])
    assert len(result) == 1
    assert result[0].id == long.id
    assert (result[0].line_start, result[0].line_end) == (11, 13)


def test_merged_finding_gets_highest_severity_in_group() -> None:
    result = dedupe(
        [
            finding(10, severity="critical", explanation="Injection."),
            finding(10, severity="low", explanation="Longer explanation of the same injection."),
        ]
    )
    assert len(result) == 1
    assert result[0].severity == "critical"
    assert result[0].explanation == "Longer explanation of the same injection."


def test_same_lines_different_category_are_both_kept() -> None:
    result = dedupe([finding(10, category="security"), finding(10, category="style")])
    assert sorted(f.category for f in result) == ["security", "style"]


def test_touching_ranges_merge_but_adjacent_ranges_do_not() -> None:
    assert len(dedupe([finding(10, 12), finding(12, 14)])) == 1  # share line 12
    assert len(dedupe([finding(10, 12), finding(13, 14)])) == 2  # no shared line


def test_chain_of_overlaps_becomes_one_finding() -> None:
    # 1-3 overlaps 3-5, 3-5 overlaps 5-7; 1-3 and 5-7 don't overlap directly.
    assert len(dedupe([finding(5, 7), finding(1, 3), finding(3, 5)])) == 1


def test_output_is_sorted_by_file_then_line() -> None:
    result = dedupe([finding(30), finding(5, file="a.py"), finding(10)])
    assert [(f.file, f.line_start) for f in result] == [
        ("a.py", 5),
        ("app/db.py", 10),
        ("app/db.py", 30),
    ]
