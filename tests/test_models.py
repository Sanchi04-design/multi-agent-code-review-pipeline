"""Tests for the reviewer data models. No LLM calls."""

import json
from typing import Any

import pytest
from pydantic import ValidationError

from code_review_pipeline.models import (
    CriticOutput,
    Finding,
    FixerOutput,
    LLMFinding,
    Patch,
    ReviewerOutput,
    ReviewReport,
    TestResult,
)


def valid_data(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "file": "app/db.py",
        "line_start": 10,
        "line_end": 12,
        "category": "security",
        "severity": "high",
        "confidence": 0.9,
        "explanation": "User input is formatted straight into a SQL string.",
        "suggested_fix": "Use a parameterized query.",
    }
    data.update(overrides)
    return data


def test_valid_llm_finding_builds() -> None:
    f = LLMFinding(**valid_data())
    assert f.file == "app/db.py"
    assert f.severity == "high"


def test_suggested_fix_is_optional() -> None:
    data = valid_data()
    del data["suggested_fix"]
    assert LLMFinding(**data).suggested_fix is None


def test_single_line_range_is_allowed() -> None:
    f = LLMFinding(**valid_data(line_start=5, line_end=5))
    assert f.line_start == f.line_end == 5


def test_finding_gets_unique_generated_id() -> None:
    a = Finding(**valid_data())
    b = Finding(**valid_data())
    assert len(a.id) == 12
    assert a.id != b.id
    assert a.source_tool is None


def test_from_llm_copies_fields_and_adds_id() -> None:
    llm = LLMFinding(**valid_data())
    f = Finding.from_llm(llm)
    assert f.model_dump(exclude={"id", "source_tool"}) == llm.model_dump()
    assert f.id


@pytest.mark.parametrize(
    "overrides",
    [
        {"line_start": 12, "line_end": 10},  # end before start
        {"line_start": 0, "line_end": 3},  # lines are 1-based
        {"confidence": 1.5},
        {"confidence": -0.1},
        {"category": "typo"},
        {"severity": "urgent"},
        {"file": ""},
        {"explanation": "   "},  # whitespace only is stripped to empty
        {"unexpected_field": "x"},  # extra="forbid"
    ],
)
def test_invalid_findings_are_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        LLMFinding(**valid_data(**overrides))


def test_missing_required_field_is_rejected() -> None:
    data = valid_data()
    del data["severity"]
    with pytest.raises(ValidationError):
        LLMFinding(**data)


def test_reviewer_output_parses_llm_json_reply() -> None:
    raw = json.dumps(
        {
            "findings": [
                valid_data(),
                valid_data(category="logic", severity="medium", line_start=3, line_end=3),
            ]
        }
    )
    out = ReviewerOutput.model_validate_json(raw)
    assert len(out.findings) == 2
    assert out.findings[1].category == "logic"


def test_reviewer_output_defaults_to_no_findings() -> None:
    assert ReviewerOutput.model_validate_json("{}").findings == []


def test_finding_json_round_trip() -> None:
    f = Finding(**valid_data())
    assert Finding.model_validate_json(f.model_dump_json()) == f


def test_llm_schema_has_expected_fields_and_no_internal_ones() -> None:
    schema = ReviewerOutput.model_json_schema()
    props = schema["$defs"]["LLMFinding"]["properties"]
    assert {"file", "line_start", "line_end", "category", "severity", "confidence"} <= set(props)
    assert "id" not in props
    assert "source_tool" not in props


def test_critic_output_parses_and_validates_confidence() -> None:
    ok = '{"verdicts": [{"finding_id": "abc", "confidence": 0.8, "reason": "Real."}]}'
    assert CriticOutput.model_validate_json(ok).verdicts[0].confidence == 0.8
    bad = '{"verdicts": [{"finding_id": "abc", "confidence": 1.5, "reason": "Real."}]}'
    with pytest.raises(ValidationError):
        CriticOutput.model_validate_json(bad)


def test_fixer_output_keeps_code_whitespace_exactly() -> None:
    out = FixerOutput(old_code="    x = 1\n", new_code="    x = 2\n", explanation="Fix.")
    assert out.old_code == "    x = 1\n"  # indentation and newline preserved, not stripped
    assert FixerOutput(old_code="x", new_code="", explanation="Delete.").new_code == ""


@pytest.mark.parametrize(
    "data",
    [
        {"old_code": "", "new_code": "x", "explanation": "Fix."},  # nothing to replace
        {"old_code": "x", "new_code": "y", "explanation": "  "},  # empty explanation
        {"old_code": "x", "new_code": "y", "explanation": "Fix.", "diff": "..."},  # extra
    ],
)
def test_invalid_fixer_output_is_rejected(data: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        FixerOutput(**data)


def test_patch_validates_status_and_attempts() -> None:
    patch = Patch(finding_id="abc", diff="--- a/x\n+++ b/x\n", attempts=2, status="passed")
    assert patch.status == "passed"
    with pytest.raises(ValidationError):
        Patch(finding_id="abc", diff="", attempts=1, status="merged")
    with pytest.raises(ValidationError):
        Patch(finding_id="abc", diff="", attempts=-1, status="failed")


def test_test_result_defaults_and_pytest_flag() -> None:
    result = TestResult(passed=False, exit_code=None, output_tail="timed out")
    assert result.timed_out is False
    assert TestResult.__test__ is False  # keeps pytest from collecting it as a test class


def test_review_report_patches_default_to_empty_and_round_trip() -> None:
    report = ReviewReport(findings=[])
    assert report.patches == []
    full = ReviewReport(
        findings=[Finding(**valid_data())],
        patches=[Patch(finding_id="abc", diff="d", attempts=1, status="failed")],
    )
    assert ReviewReport.model_validate_json(full.model_dump_json()) == full
