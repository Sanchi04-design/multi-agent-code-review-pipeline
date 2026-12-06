"""Data models for reviewer findings.

Two layers:
- ``LLMFinding`` / ``ReviewerOutput``: the shape we ask the LLM to return.
- ``Finding``: our internal object, which adds fields only our code sets (``id``, ``source_tool``).
"""

from typing import Annotated, Literal, Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Category = Literal["security", "logic", "performance", "style"]
Severity = Literal["low", "medium", "high", "critical"]

# A string that is stripped of surrounding whitespace and must not end up empty.
NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def _new_finding_id() -> str:
    """Return a short random id, e.g. 'a3f9c2e17b04'."""
    return uuid4().hex[:12]


class LLMFinding(BaseModel):
    """One issue, as reported by the reviewer LLM."""

    model_config = ConfigDict(extra="forbid")

    file: NonEmptyStr = Field(description="Path of the file, exactly as shown in the diff.")
    line_start: int = Field(ge=1, description="First affected line in the new file (1-based).")
    line_end: int = Field(ge=1, description="Last affected line in the new file (1-based).")
    category: Category
    severity: Severity
    confidence: float = Field(
        ge=0.0, le=1.0, description="How sure the reviewer is that this is a real issue, 0 to 1."
    )
    explanation: NonEmptyStr = Field(description="What is wrong and why it matters.")
    suggested_fix: str | None = Field(
        default=None, description="Short description or snippet of a fix, if one is clear."
    )

    @model_validator(mode="after")
    def _check_line_range(self) -> Self:
        if self.line_end < self.line_start:
            raise ValueError(
                f"line_end ({self.line_end}) must be >= line_start ({self.line_start})"
            )
        return self


class Finding(LLMFinding):
    """A finding inside the pipeline: the LLM's fields plus fields set by our code."""

    id: str = Field(default_factory=_new_finding_id)
    source_tool: str | None = None  # e.g. "semgrep:python.sqli"; None while no analyzers run

    @classmethod
    def from_llm(cls, llm_finding: LLMFinding, source_tool: str | None = None) -> Self:
        """Promote an LLM finding to a pipeline finding with a fresh id."""
        return cls(**llm_finding.model_dump(), source_tool=source_tool)


class ReviewerOutput(BaseModel):
    """The full reply we require from the reviewer LLM (its structured-output schema)."""

    model_config = ConfigDict(extra="forbid")

    findings: list[LLMFinding] = Field(
        default_factory=list, description="Every issue found. Empty if the diff looks fine."
    )


class FixerOutput(BaseModel):
    """The reply we require from the fixer LLM: one exact search-and-replace edit.

    Our code checks the edit and turns it into a unified diff; the LLM never writes diffs.
    """

    model_config = ConfigDict(extra="forbid")

    # Plain str, not NonEmptyStr: indentation and blank lines in code must be kept exactly.
    old_code: str = Field(
        min_length=1,
        description="Exact lines copied from the file, with indentation, to be replaced. "
        "Must appear exactly once in the file.",
    )
    new_code: str = Field(description="The replacement lines (may be empty to delete).")
    explanation: NonEmptyStr = Field(description="One or two sentences on what the fix does.")


class Patch(BaseModel):
    """A fix for one finding, and whether it passed the repo's tests in the sandbox."""

    finding_id: str
    diff: str  # unified diff; empty if no valid edit was produced
    attempts: int = Field(ge=0)
    status: Literal["pending", "passed", "failed"]
    # True if Ruff and Bandit were re-run on the patched file and reported nothing new.
    analyzers_checked: bool = False


class TestResult(BaseModel):
    """The outcome of running the repo's test command in the sandbox."""

    __test__ = False  # the name starts with "Test": tell pytest this is not a test class

    passed: bool
    exit_code: int | None  # None if the command never finished (timeout, sandbox error)
    output_tail: str  # last part of the test output, fed back to the fixer on failure
    timed_out: bool = False


class ReviewReport(BaseModel):
    """What the CLI prints: accepted findings, plus patches when --fix is used."""

    findings: list[Finding]
    patches: list[Patch] = Field(default_factory=list)


class ReviewRun(BaseModel):
    """A review plus what the evaluation needs: the findings before the critic filtered them
    (for the with vs without critic ablation) and the repo context the reviewers got."""

    report: ReviewReport
    pre_critic: list[Finding]
    repo_context: list["SimilarChunk"] = Field(default_factory=list)


class CriticVerdict(BaseModel):
    """The critic's judgement of one finding."""

    model_config = ConfigDict(extra="forbid")

    finding_id: NonEmptyStr = Field(description="The id of the finding being judged.")
    confidence: float = Field(
        ge=0.0, le=1.0, description="How likely the finding is a real issue in this change, 0 to 1."
    )
    reason: NonEmptyStr = Field(description="One sentence explaining the confidence.")


class CriticOutput(BaseModel):
    """The full reply we require from the critic LLM: one verdict per finding."""

    model_config = ConfigDict(extra="forbid")

    verdicts: list[CriticVerdict] = Field(default_factory=list)


class ReviewComment(BaseModel):
    """One inline PR comment on the new side of the diff (lines ``start_line``..``line``)."""

    model_config = ConfigDict(extra="forbid")

    path: NonEmptyStr
    line: int = Field(ge=1)  # last line the comment covers (GitHub's "line")
    start_line: int | None = Field(default=None, ge=1)  # first line, only for multi-line
    body: NonEmptyStr

    @model_validator(mode="after")
    def _start_before_line(self) -> Self:
        if self.start_line is not None and self.start_line >= self.line:
            raise ValueError("start_line must be before line (omit it for a one-line comment)")
        return self


class ReviewPayload(BaseModel):
    """One GitHub review: a summary body plus inline comments."""

    model_config = ConfigDict(extra="forbid")

    body: NonEmptyStr
    comments: list[ReviewComment] = Field(default_factory=list)


class PullRequestSnapshot(BaseModel):
    """What the pipeline needs from a PR, read at one moment (its head commit)."""

    repo: str  # "owner/name" of the base repository
    number: int = Field(ge=1)
    head_sha: str
    diff: str  # unified diff built from the PR's changed files


class ToolFinding(BaseModel):
    """One problem reported by a deterministic analyzer (Ruff, Bandit), not by an LLM."""

    model_config = ConfigDict(extra="forbid")

    tool: Literal["ruff", "bandit"]
    rule: NonEmptyStr  # e.g. "F401" (Ruff) or "B608" (Bandit)
    file: NonEmptyStr  # relative to the repo root
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    severity: Severity
    message: NonEmptyStr

    @property
    def source_tool(self) -> str:
        """The value for Finding.source_tool, e.g. "bandit:B608"."""
        return f"{self.tool}:{self.rule}"


class SimilarChunk(BaseModel):
    """Code from elsewhere in the repo, similar to a changed function (repo RAG)."""

    path: str
    symbol: str
    start_line: int
    end_line: int
    text: str
    distance: float  # cosine distance: 0 = same direction, 2 = opposite


ReviewRun.model_rebuild()  # SimilarChunk is defined after ReviewRun
