"""Turn a ReviewReport into one GitHub review: a summary plus inline comments.

Pure functions, no GitHub calls: ``build_review(report, pr_diff)`` returns a ReviewPayload
that github_client.post_review sends.

GitHub only accepts inline comments on lines shown in the PR diff, so every comment is
anchored to a run of visible lines inside the finding's range. A fix becomes a one-click
*suggestion block* when it passed the tests and replaces lines that are all in the diff:
GitHub replaces exactly the commented lines with the block's content.
"""

import re
from collections import Counter
from dataclasses import dataclass

from unidiff.patch import Hunk

from code_review_pipeline.diff_parser import parse_diff, visible_lines
from code_review_pipeline.models import (
    Category,
    Finding,
    Patch,
    ReviewComment,
    ReviewPayload,
    ReviewReport,
    Severity,
)

SEVERITY_ORDER: list[Severity] = ["critical", "high", "medium", "low"]
CATEGORY_ORDER: list[Category] = ["security", "logic", "performance", "style"]  # for ties

FOOTER = (
    "<sub>Automated review. Findings were checked by a critic; a fix is suggested only if "
    "the repo's tests passed with it in a sandbox. A human decides what to merge.</sub>"
)


@dataclass(frozen=True)
class Suggestion:
    """A passed patch as GitHub can show it: replace lines ``start``..``end`` with ``text``."""

    start: int
    end: int
    text: str


def _neutralize(text: str) -> str:
    """Stop LLM-written prose from pinging people: "@name" would notify a GitHub user.

    The LLM read untrusted code, so its text could carry injected @mentions.
    A zero-width space after "@" keeps the text readable but not a mention.
    """
    return re.sub(r"@(?=[A-Za-z0-9])", "@​", text)


def _fence(text: str, info: str) -> str:
    """A fenced code block whose fence is longer than any backtick run inside ``text``."""
    longest = max((len(m) for m in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    if not text:  # an empty suggestion block deletes the lines
        return f"{fence}{info}\n{fence}"
    return f"{fence}{info}\n{text}\n{fence}"


def _anchor(finding: Finding, visible: set[int]) -> tuple[int, int] | None:
    """The first run of consecutive visible lines inside the finding's range, if any.

    Consecutive visible lines are always in the same hunk, which GitHub requires for a
    multi-line comment.
    """
    lines = [n for n in range(finding.line_start, finding.line_end + 1) if n in visible]
    if not lines:
        return None
    end = lines[0]
    while end + 1 in lines:
        end += 1
    return lines[0], end


def _suggestion_from_hunk(hunk: Hunk) -> Suggestion | None:
    changed = [i for i, line in enumerate(hunk) if line.is_added or line.is_removed]
    if not changed:
        return None
    span = list(hunk)[changed[0] : changed[-1] + 1]
    old = [line.source_line_no for line in span if line.source_line_no is not None]
    if not old:
        return None  # a pure insertion replaces no line, so it can't be a suggestion
    new = [line.value.rstrip("\n") for line in span if line.is_added or line.is_context]
    return Suggestion(start=old[0], end=old[-1], text="\n".join(new))


def suggestion_for(patch: Patch, path: str, visible: set[int]) -> Suggestion | None:
    """The patch as a suggestion block, or None if GitHub can't show it as one.

    Needs: one file (``path``), one hunk, at least one replaced line, and every replaced
    line visible in the PR diff.
    """
    files = parse_diff(patch.diff)
    if len(files) != 1 or files[0].path != path or len(files[0]) != 1:
        return None
    suggestion = _suggestion_from_hunk(files[0][0])
    if suggestion is None:
        return None
    if not all(n in visible for n in range(suggestion.start, suggestion.end + 1)):
        return None
    return suggestion


def _heading(finding: Finding) -> str:
    return f"**{finding.severity.capitalize()} · {finding.category}**"


def _fix_section(patch: Patch | None, suggestion: Suggestion | None) -> str | None:
    if patch is None or patch.status != "passed":
        if patch is not None and patch.status == "failed" and patch.attempts > 0:
            return f"_A fix was tried {patch.attempts} time(s) but did not pass the tests._"
        return None
    checks = "the tests passed" + (
        " and Ruff and Bandit report nothing new" if patch.analyzers_checked else ""
    )
    verified = f"Verified fix: {checks} with it in the sandbox (attempt {patch.attempts})."
    if suggestion is not None:
        return f"{verified}\n\n{_fence(suggestion.text, 'suggestion')}"
    return f"{verified}\n\n{_fence(patch.diff.rstrip(chr(10)), 'diff')}"


def _comment_body(
    finding: Finding, also: list[Finding], patch: Patch | None, suggestion: Suggestion | None
) -> str:
    parts = [_heading(finding), _neutralize(finding.explanation)]
    also_as = [c for c in dict.fromkeys(f.category for f in also) if c != finding.category]
    if also:
        parts.append(f"_Also flagged as: {', '.join(also_as) or finding.category}._")
    fix = _fix_section(patch, suggestion)
    if fix is not None:
        parts.append(fix)
    if finding.suggested_fix and (patch is None or patch.status != "passed"):
        parts.append(f"Suggested fix (not verified): {_neutralize(finding.suggested_fix)}")
    return "\n\n".join(parts)


def _summary(findings: list[Finding], patches: list[Patch], not_inline: list[Finding]) -> str:
    lines = ["## AI code review", ""]
    if not findings:
        lines.append("No issues found.")
    else:
        counts = Counter(f.severity for f in findings)
        by_severity = ", ".join(f"{counts[s]} {s}" for s in SEVERITY_ORDER if counts[s])
        lines.append(f"Found {len(findings)} issue(s): {by_severity}.")
    tried = [p for p in patches if p.attempts > 0]
    if tried:
        passed = sum(p.status == "passed" for p in tried)
        lines.append(f"Verified fixes: {passed} of {len(tried)} attempted, shown inline.")
    if not_inline:
        lines += ["", "Not on a line in this diff:"]
        lines += [
            f"- `{f.file}:{f.line_start}` {_heading(f)}: {_neutralize(f.explanation)}"
            for f in not_inline
        ]
    lines += ["", FOOTER]
    return "\n".join(lines)


def _overlaps(a: Finding, b: Finding) -> bool:
    return a.file == b.file and a.line_start <= b.line_end and b.line_start <= a.line_end


def _passed_diff(patch: Patch | None) -> str | None:
    return patch.diff if patch is not None and patch.status == "passed" else None


def merge_same_fix(
    ordered: list[Finding], patch_for: dict[str, Patch]
) -> list[tuple[Finding, list[Finding]]]:
    """Group findings that overlap AND got the identical passed fix: one bug reported by two
    specialists (e.g. logic and security). Each group is (finding shown, others folded in);
    the first finding in ``ordered`` order is the one shown."""
    groups: list[tuple[Finding, list[Finding]]] = []
    for finding in ordered:
        diff = _passed_diff(patch_for.get(finding.id))
        group = next(
            (
                (shown, also)
                for shown, also in groups
                if diff is not None
                and _passed_diff(patch_for.get(shown.id)) == diff
                and _overlaps(shown, finding)
            ),
            None,
        )
        if group is not None:
            group[1].append(finding)
        else:
            groups.append((finding, []))
    return groups


def build_review(report: ReviewReport, pr_diff: str) -> ReviewPayload:
    """One review for the PR: inline comments on its diff, plus a summary body."""
    visible = visible_lines(parse_diff(pr_diff))
    patch_for = {p.finding_id: p for p in report.patches}
    # Highest severity first (security first on a tie): it is shown when findings merge,
    # and gets first claim on lines for its suggestion block.
    ordered = sorted(
        report.findings,
        key=lambda f: (
            SEVERITY_ORDER.index(f.severity),
            CATEGORY_ORDER.index(f.category),
            f.file,
            f.line_start,
        ),
    )
    groups = merge_same_fix(ordered, patch_for)

    comments: list[ReviewComment] = []
    not_inline: list[Finding] = []
    claimed: dict[str, set[int]] = {}  # lines already covered by a suggestion, per file
    for finding, also in groups:
        shown = visible.get(finding.file, set())
        patch = patch_for.get(finding.id)
        suggestion = None
        if patch is not None and patch.status == "passed":
            suggestion = suggestion_for(patch, finding.file, shown)
            if suggestion is not None:
                lines = set(range(suggestion.start, suggestion.end + 1))
                if lines & claimed.get(finding.file, set()):
                    suggestion = None  # overlaps a higher-severity suggestion: show a diff
                else:
                    claimed.setdefault(finding.file, set()).update(lines)

        if suggestion is not None:
            start, end = suggestion.start, suggestion.end  # GitHub replaces these lines
        else:
            anchor = _anchor(finding, shown)
            if anchor is None:
                not_inline.append(finding)
                continue
            start, end = anchor
        comments.append(
            ReviewComment(
                path=finding.file,
                line=end,
                start_line=start if start < end else None,
                body=_comment_body(finding, also, patch, suggestion),
            )
        )
    reported = [finding for finding, _ in groups]  # merged findings count once
    reported_patches = [patch_for[f.id] for f in reported if f.id in patch_for]
    return ReviewPayload(body=_summary(reported, reported_patches, not_inline), comments=comments)
