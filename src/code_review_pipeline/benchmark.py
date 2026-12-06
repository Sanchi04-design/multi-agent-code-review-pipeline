"""The evaluation benchmark: small self-contained repos with a change to review.

Each case is a folder ``benchmark/cases/<name>/``:

    case.json    what the case is (see Case)
    repo/        the repo AFTER the change: what the pipeline reviews, analyzes and fixes
    change.diff  the change under review (before -> after), as `git diff` shows it
    fix.diff     bug cases only: the known fix (after -> fixed); the tests pass with it

A bug case's test command fails on ``repo/`` and passes once ``fix.diff`` is applied; a clean
case's tests pass as they are. A bug the tests can't show (a slow query, say) is marked
``tests_catch_bug: false``: its tests pass both ways, and it is scored on detection only.
tests/test_benchmark_docker.py checks all this in the sandbox.
Cases are code under review: they are only read here, and their tests run only in the
sandbox.
"""

import json
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from code_review_pipeline.models import Category, Finding

BENCHMARK_DIR = Path(__file__).resolve().parents[2] / "benchmark" / "cases"

CaseKind = Literal["bug", "clean"]


class Case(BaseModel):
    """One benchmark case, from its case.json (plus the folder it lives in)."""

    model_config = ConfigDict(extra="forbid")

    name: str
    kind: CaseKind
    description: str
    test_cmd: str = "python -m pytest -q"
    # Bug cases only: where the seeded bug is (new-file line numbers in change.diff).
    category: Category | None = None
    file: str | None = None
    lines: list[int] = Field(default_factory=list)
    tests_catch_bug: bool = True  # False: performance-style bug, scored on detection only
    folder: Path = Field(exclude=True)

    @model_validator(mode="after")
    def _bug_fields_match_kind(self) -> Self:
        bug_fields = (self.category, self.file, self.lines)
        if self.kind == "bug" and not all(bug_fields):
            raise ValueError(f"{self.name}: a bug case needs category, file and lines")
        if self.kind == "clean" and (any(bug_fields) or not self.tests_catch_bug):
            raise ValueError(f"{self.name}: a clean case has no category, file or lines")
        return self

    @property
    def repo(self) -> Path:
        return self.folder / "repo"

    @property
    def change_diff(self) -> str:
        return (self.folder / "change.diff").read_text()

    @property
    def fix_diff(self) -> str | None:
        path = self.folder / "fix.diff"
        return path.read_text() if path.exists() else None


def load_case(folder: Path) -> Case:
    data = json.loads((folder / "case.json").read_text())
    return Case.model_validate({**data, "name": folder.name, "folder": folder})


def load_cases(root: Path = BENCHMARK_DIR) -> list[Case]:
    """All cases under ``root``, sorted by name."""
    return [
        load_case(folder) for folder in sorted(root.iterdir()) if (folder / "case.json").exists()
    ]


def is_hit(finding: Finding, case: Case) -> bool:
    """True if the finding reports the case's seeded bug: same file and category, and its
    line range touches one of the bug's lines."""
    return (
        case.kind == "bug"
        and finding.file == case.file
        and finding.category == case.category
        and any(finding.line_start <= n <= finding.line_end for n in case.lines)
    )
