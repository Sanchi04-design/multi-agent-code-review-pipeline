"""Retry loop: fixer → sandbox, feeding failures back, up to MAX_ATTEMPTS times.

A patch is only ``passed`` if the repo's tests pass with it applied in the sandbox AND
Ruff and Bandit, re-run on the patched file, report no problem the file didn't already
have. A finding whose patch never passes keeps a ``failed`` patch and is still reported.
"""

import logging
from pathlib import Path

from code_review_pipeline.analyzers import AnalyzerError, analyze_file, new_problems
from code_review_pipeline.fixer import FileNotFixable, FixRejected, propose_fix
from code_review_pipeline.gateway import LLMResponseError
from code_review_pipeline.models import Finding, Patch, ToolFinding
from code_review_pipeline.sandbox import DEFAULT_TEST_CMD, run_tests

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3


def _format_problems(problems: list[ToolFinding]) -> str:
    return "\n".join(f"- {p.source_tool} line {p.line_start}: {p.message}" for p in problems)


def fix_finding(
    finding: Finding,
    repo: Path,
    test_cmd: str = DEFAULT_TEST_CMD,
    model: str | None = None,
    max_attempts: int = MAX_ATTEMPTS,
) -> Patch:
    """Try up to ``max_attempts`` times to produce a patch that passes the repo's tests.

    SandboxError (Docker itself broken) and API errors are not caught: they stop the run.
    """
    where = f"{finding.file}:{finding.line_start}"
    feedback: str | None = None
    last_diff = ""
    before: list[ToolFinding] | None = None  # analyzer results on the unpatched file

    for attempt in range(1, max_attempts + 1):
        try:
            diff = propose_fix(finding, repo, feedback, model)
        except FileNotFixable as e:
            logger.warning("Not fixing %s: %s", where, e)
            return Patch(finding_id=finding.id, diff="", attempts=0, status="failed")
        except (FixRejected, LLMResponseError) as e:
            logger.info("Fix attempt %d for %s rejected: %s", attempt, where, e)
            feedback = f"Your edit was rejected: {e}"
            continue

        last_diff = diff
        result = run_tests(repo, diff, test_cmd)
        if result.passed:
            try:
                if before is None:
                    before = analyze_file(repo, finding.file)
                after = analyze_file(repo, finding.file, diff) if before is not None else None
            except AnalyzerError as e:  # the analyzers broke, not the patch: tests decide
                logger.warning("Could not re-run the analyzers for %s: %s", where, e)
                before = after = None
            added = new_problems(before, after) if before is not None and after is not None else []
            if not added:
                logger.info("Fix for %s passed on attempt %d", where, attempt)
                return Patch(
                    finding_id=finding.id,
                    diff=diff,
                    attempts=attempt,
                    status="passed",
                    analyzers_checked=after is not None,
                )
            logger.info("Fix attempt %d for %s adds analyzer problems", attempt, where)
            feedback = (
                f"Your edit:\n{diff}\nThe tests passed, but the analyzers report new "
                f"problems in the patched file:\n{_format_problems(added)}\n"
                "Fix the finding without adding these problems."
            )
            continue

        outcome = "The tests timed out." if result.timed_out else "The tests failed."
        logger.info("Fix attempt %d for %s: %s", attempt, where, outcome)
        feedback = f"Your edit:\n{diff}\n{outcome} Test output (end):\n{result.output_tail}"

    logger.warning("No passing fix for %s after %d attempts", where, max_attempts)
    return Patch(finding_id=finding.id, diff=last_diff, attempts=max_attempts, status="failed")
