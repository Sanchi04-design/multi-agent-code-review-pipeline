"""Aggregator: merge duplicate findings from the parallel reviewers. No LLM.

Two findings are duplicates when they are in the same file, have the same category and
their line ranges overlap. Each group of duplicates becomes one finding: the one with the
longest explanation, raised to the highest severity in the group.
"""

from code_review_pipeline.models import Finding

_SEVERITY_RANK = {"low": 0, "medium": 1, "high": 2, "critical": 3}


def _merge(group: list[Finding]) -> Finding:
    best = max(group, key=lambda f: len(f.explanation))
    worst = max(group, key=lambda f: _SEVERITY_RANK[f.severity])
    return best.model_copy(update={"severity": worst.severity})


def dedupe(findings: list[Finding]) -> list[Finding]:
    """Return findings with duplicates merged, sorted by file, line and category."""
    ordered = sorted(findings, key=lambda f: (f.file, f.category, f.line_start, f.line_end))
    merged: list[Finding] = []
    group: list[Finding] = []
    group_end = 0
    for finding in ordered:
        same_place = (
            bool(group)
            and finding.file == group[0].file
            and finding.category == group[0].category
            and finding.line_start <= group_end  # sorted by start, so this means "overlaps"
        )
        if same_place:
            group.append(finding)
            group_end = max(group_end, finding.line_end)
        else:
            if group:
                merged.append(_merge(group))
            group = [finding]
            group_end = finding.line_end
    if group:
        merged.append(_merge(group))
    return sorted(merged, key=lambda f: (f.file, f.line_start, f.category))
