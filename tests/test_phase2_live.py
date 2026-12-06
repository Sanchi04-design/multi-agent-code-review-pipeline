"""Phase 2 exit check: the graph against the Phase 1 baseline, with real Gemini calls.

Excluded from normal runs. Run with: uv run pytest -m live -k phase2 -s
Reviews 6 example diffs (2 seeded bugs, 4 clean) with both the baseline (1 call each) and
the graph (up to 5 calls each): at most 36 calls to REVIEW_MODEL_EXIT_CHECK.

Passes if:
  (a) the graph catches both seeded bugs,
  (b) every graph finding has a critic confidence >= 0.6 and no duplicates remain,
  (c) the graph has fewer security/logic false positives than the baseline (or both 0).
"""

import os

import pytest
from dotenv import load_dotenv
from exit_check_cases import CLEAN_DIFFS, SEEDED_BUGS, false_positives, is_hit, read_example

from code_review_pipeline.aggregator import dedupe
from code_review_pipeline.critic import MIN_CONFIDENCE
from code_review_pipeline.graph import run_review
from code_review_pipeline.models import Finding, ReviewReport
from code_review_pipeline.reviewer import BASELINE, review_diff

load_dotenv()
MODEL = os.environ.get("REVIEW_MODEL_EXIT_CHECK")

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.environ.get("GEMINI_API_KEY"), reason="GEMINI_API_KEY not set"),
    pytest.mark.skipif(not MODEL, reason="REVIEW_MODEL_EXIT_CHECK not set"),
]

ALL_DIFFS = [bug.diff_name for bug in SEEDED_BUGS] + CLEAN_DIFFS


def _show(label: str, findings: list[Finding]) -> None:
    print(f"  {label}: {ReviewReport(findings=findings).model_dump_json(indent=2)}")


def test_phase2_graph_vs_baseline() -> None:
    baseline_fp: dict[str, int] = {}
    graph_fp: dict[str, int] = {}
    missed: list[str] = []
    structure_problems: list[str] = []

    for name in ALL_DIFFS:
        diff = read_example(name)
        baseline = review_diff(diff, BASELINE, MODEL)
        graph = run_review(diff, model=MODEL).findings
        print(f"\n=== {name} ({MODEL})")
        _show("baseline", baseline)
        _show("graph", graph)

        baseline_fp[name] = len(false_positives(baseline, name))
        graph_fp[name] = len(false_positives(graph, name))
        bug = next((b for b in SEEDED_BUGS if b.diff_name == name), None)
        if bug and not any(is_hit(f, bug) for f in graph):
            missed.append(name)
        if any(f.confidence < MIN_CONFIDENCE for f in graph):
            structure_problems.append(f"{name}: a finding below the critic threshold")
        if len(dedupe(graph)) != len(graph):
            structure_problems.append(f"{name}: duplicate findings left")

    print("\n=== False positives (security/logic) per diff: baseline vs graph")
    for name in ALL_DIFFS:
        print(f"  {name:28} {baseline_fp[name]:>3} {graph_fp[name]:>6}")
    total_baseline, total_graph = sum(baseline_fp.values()), sum(graph_fp.values())
    print(f"  {'TOTAL':28} {total_baseline:>3} {total_graph:>6}")

    assert not missed, f"(a) graph missed seeded bug(s) in: {missed}"
    assert not structure_problems, f"(b) {structure_problems}"
    assert total_graph < total_baseline or total_graph == total_baseline == 0, (
        f"(c) graph false positives {total_graph} not below baseline {total_baseline}"
    )
