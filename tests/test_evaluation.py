"""Tests for the eval runner, scorer and report. No LLM, no Docker, no database."""

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from litellm.exceptions import RateLimitError

from code_review_pipeline import evaluation
from code_review_pipeline.benchmark import Case, load_cases
from code_review_pipeline.evaluation import (
    CaseResult,
    EvalError,
    RunMeta,
    load_results,
    percentile,
    report,
    run_eval,
    score,
)
from code_review_pipeline.gateway import LLMResponseError
from code_review_pipeline.models import Finding, Patch, ReviewReport, ReviewRun, SimilarChunk
from code_review_pipeline.usage import Usage

MODEL = "gemini/test-model"


def make_case(tmp_path: Path, name: str, kind: str = "bug", **fields: Any) -> Case:
    folder = tmp_path / "cases" / name
    (folder / "repo").mkdir(parents=True)
    (folder / "change.diff").write_text(f"diff for {name}\n")
    if kind == "bug":
        fields = {"category": "security", "file": "app.py", "lines": [5], **fields}
    return Case(name=name, kind=kind, description=name, folder=folder, **fields)  # type: ignore[arg-type]


def finding(
    category: str = "security", file: str = "app.py", start: int = 5, end: int = 5
) -> Finding:
    return Finding(
        file=file, line_start=start, line_end=end, category=category,  # type: ignore[arg-type]
        severity="high", confidence=0.9, explanation="x",
    )  # fmt: skip


def result(
    case: str,
    findings: list[Finding],
    pre_critic: list[Finding] | None = None,
    patches: list[Patch] | None = None,
    fix: bool = False,
    cost: float = 0.01,
    duration: float = 10.0,
    config: str = "graph-no-rag",
) -> CaseResult:
    return CaseResult(
        case=case, config=config, fix=fix, model=MODEL, findings=findings,  # type: ignore[arg-type]
        pre_critic=pre_critic, patches=patches or [],
        usage=Usage(calls=5, prompt_tokens=1000, completion_tokens=100, cost_usd=cost),
        duration_s=duration, finished_at=datetime.now(UTC),
    )  # fmt: skip


def patch(status: str = "passed", attempts: int = 1) -> Patch:
    return Patch(finding_id="f", diff="d", attempts=attempts, status=status)  # type: ignore[arg-type]


@pytest.fixture
def fake_graph(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Replace the graph with a fake that finds the seeded bug and records each call."""
    calls: list[dict[str, Any]] = []

    def fake(diff_text: str, **kwargs: Any) -> ReviewRun:
        calls.append({"diff": diff_text, "db": os.environ.get("DATABASE_URL"), **kwargs})
        chunk = SimilarChunk(
            path="a.py", symbol="f", start_line=1, end_line=2, text="", distance=0.1
        )
        patches = [patch()] if kwargs.get("repo") else []
        return ReviewRun(
            report=ReviewReport(findings=[finding()], patches=patches),
            pre_critic=[finding(), finding("style")],
            repo_context=[chunk],
        )

    monkeypatch.setattr(evaluation, "run_review_detailed", fake)
    return calls


# --- Running ----------------------------------------------------------------------------


def test_run_saves_each_case_and_meta(tmp_path: Path, fake_graph: list[dict[str, Any]]) -> None:
    cases = [make_case(tmp_path, "a"), make_case(tmp_path, "b", kind="clean")]
    out = tmp_path / "out"
    lines: list[str] = []

    summary = run_eval("graph-no-rag", False, MODEL, cases, out, progress=lines.append)

    assert summary.done == ["a", "b"] and not summary.skipped and not summary.failed
    meta, results = load_results(out)
    assert meta == RunMeta(config="graph-no-rag", fix=False, model=MODEL)
    assert [r.case for r in results] == ["a", "b"]
    assert results[0].pre_critic is not None and len(results[0].pre_critic) == 2
    assert results[0].repo_context == ["a.py:f"]
    assert fake_graph[0]["code_dir"] == cases[0].repo and fake_graph[0]["repo"] is None
    assert "hit" in lines[0] and not list(out.glob("*.tmp"))


def test_rerun_skips_finished_cases(tmp_path: Path, fake_graph: list[dict[str, Any]]) -> None:
    cases = [make_case(tmp_path, "a"), make_case(tmp_path, "b")]
    out = tmp_path / "out"
    run_eval("graph-no-rag", False, MODEL, cases[:1], out, progress=lambda _: None)

    summary = run_eval("graph-no-rag", False, MODEL, cases, out, progress=lambda _: None)

    assert summary.skipped == ["a"] and summary.done == ["b"]
    assert [c["diff"] for c in fake_graph] == ["diff for a\n", "diff for b\n"]


def test_api_error_stops_and_keeps_saved_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases = [make_case(tmp_path, n) for n in ("a", "b", "c")]

    def fake(diff_text: str, **kwargs: Any) -> ReviewRun:
        if "b" in diff_text:
            raise RateLimitError(message="limit: 0", llm_provider="gemini", model=MODEL)
        return ReviewRun(report=ReviewReport(findings=[]), pre_critic=[])

    monkeypatch.setattr(evaluation, "run_review_detailed", fake)
    out = tmp_path / "out"
    with pytest.raises(EvalError, match="stopped at b .*Rerun"):
        run_eval("graph-no-rag", False, MODEL, cases, out, progress=lambda _: None)
    assert sorted(p.name for p in out.iterdir()) == ["a.json", "run.json"]


def test_bad_model_reply_skips_only_that_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases = [make_case(tmp_path, "a"), make_case(tmp_path, "b")]

    def fake(diff_text: str, **kwargs: Any) -> ReviewRun:
        if "a" in diff_text:
            raise LLMResponseError("not JSON")
        return ReviewRun(report=ReviewReport(findings=[]), pre_critic=[])

    monkeypatch.setattr(evaluation, "run_review_detailed", fake)
    summary = run_eval("graph-no-rag", False, MODEL, cases, tmp_path / "out", lambda _: None)
    assert summary.failed == ["a"] and summary.done == ["b"]
    assert not (tmp_path / "out" / "a.json").exists()  # retried on the next run


def test_refuses_to_mix_runs(tmp_path: Path, fake_graph: list[dict[str, Any]]) -> None:
    cases = [make_case(tmp_path, "a")]
    out = tmp_path / "out"
    run_eval("graph-no-rag", False, MODEL, cases, out, progress=lambda _: None)
    with pytest.raises(EvalError, match="another --out"):
        run_eval("graph-no-rag", False, "gemini/other", cases, out, progress=lambda _: None)
    with pytest.raises(EvalError, match="another --out"):
        run_eval("graph-no-rag", True, MODEL, cases, out, progress=lambda _: None)


def test_single_cannot_fix(tmp_path: Path) -> None:
    with pytest.raises(EvalError, match="--fix needs the graph"):
        run_eval("single", True, MODEL, [], tmp_path / "out")


def test_single_runs_the_baseline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def fake(diff_text: str, specialist: Any, model: str | None) -> list[Finding]:
        seen.append(specialist.name)
        return [finding()]

    monkeypatch.setattr(evaluation, "review_diff", fake)
    run_eval("single", False, MODEL, [make_case(tmp_path, "a")], tmp_path / "out", lambda _: None)
    _, (saved,) = load_results(tmp_path / "out")
    assert seen == [evaluation.BASELINE.name] and saved.pre_critic is None


def test_no_rag_blanks_database_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_graph: list[dict[str, Any]]
) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://example.invalid/db")
    run_eval(
        "graph-no-rag", False, MODEL, [make_case(tmp_path, "a")], tmp_path / "o", lambda _: None
    )
    assert fake_graph[0]["db"] == ""
    assert os.environ["DATABASE_URL"] == "postgresql://example.invalid/db"  # restored


def test_graph_indexes_each_repo_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_graph: list[dict[str, Any]]
) -> None:
    indexed: list[Path] = []
    monkeypatch.setattr(evaluation, "_index", lambda case: indexed.append(case.repo))
    cases = [make_case(tmp_path, "a"), make_case(tmp_path, "b")]
    run_eval("graph", True, MODEL, cases, tmp_path / "out", progress=lambda _: None)
    assert indexed == [c.repo for c in cases]
    assert fake_graph[0]["repo"] == cases[0].repo  # --fix passes the repo to fix in


def test_graph_needs_a_database(tmp_path: Path, fake_graph: list[dict[str, Any]]) -> None:
    with pytest.raises(EvalError, match="needs DATABASE_URL"):
        run_eval("graph", False, MODEL, [make_case(tmp_path, "a")], tmp_path / "out")


# --- Scoring ----------------------------------------------------------------------------


def test_percentile_nearest_rank() -> None:
    assert percentile([], 50) is None
    assert percentile([3.0, 1.0, 2.0, 4.0], 50) == 2.0
    assert percentile([float(n) for n in range(1, 21)], 95) == 19.0
    assert percentile([5.0], 95) == 5.0


def test_score_detection(tmp_path: Path) -> None:
    sec = make_case(tmp_path, "sec")
    logic = make_case(tmp_path, "logic", category="logic", file="m.py", lines=[3])
    perf = make_case(tmp_path, "perf", category="performance", tests_catch_bug=False)
    clean = make_case(tmp_path, "clean", kind="clean")
    results = [
        result("sec", [finding(), finding("style")]),  # hit + an extra style finding
        result("logic", [finding("security", "m.py", 3, 3)]),  # wrong category: a miss
        result("perf", [finding("performance")]),  # hit
        result("clean", [finding("logic"), finding("style")]),
    ]

    m = score(results, [sec, logic, perf, clean])

    d = m.accepted
    assert (m.cases, m.bug_cases, m.clean_cases) == (4, 3, 1)
    assert d.recall == pytest.approx(2 / 3)
    assert d.recall_security_logic == 0.5
    assert d.recall_by_category == {"logic": 0.0, "performance": 1.0, "security": 1.0}
    assert d.precision == 0.5  # 2 matched of 4 findings on bug cases
    assert d.precision_security_logic == 0.5  # sec+logic findings on sec+logic cases: 1 of 2
    assert d.fp_per_clean_case == 2.0 and d.fp_per_clean_case_security_logic == 1.0
    assert m.fix_success is None  # not a --fix run


def test_score_critic_ablation_cost_and_latency(tmp_path: Path) -> None:
    cases = [make_case(tmp_path, "a"), make_case(tmp_path, "b", kind="clean")]
    results = [
        result("a", [], pre_critic=[finding()], cost=0.02, duration=10.0),
        result("b", [], pre_critic=[finding("logic")], cost=0.04, duration=30.0),
    ]
    m = score(results, cases)
    assert m.accepted.recall == 0.0 and m.accepted.precision is None
    assert m.before_critic is not None
    assert m.before_critic.recall == 1.0 and m.before_critic.fp_per_clean_case == 1.0
    assert m.cost_usd_per_pr == pytest.approx(0.03) and m.cost_known
    assert m.tokens_per_pr == 1100 and m.calls_per_pr == 5
    assert (m.latency_p50_s, m.latency_p95_s) == (10.0, 30.0)


def test_score_single_has_no_critic_ablation(tmp_path: Path) -> None:
    m = score([result("a", [finding()], config="single")], [make_case(tmp_path, "a")])
    assert m.before_critic is None


def test_score_fix_success(tmp_path: Path) -> None:
    cases = [
        make_case(tmp_path, "first"),  # detected, fixed on attempt 1
        make_case(tmp_path, "retry"),  # detected, fixed on attempt 2
        make_case(tmp_path, "failed"),  # detected, patch failed
        make_case(tmp_path, "missed"),  # not detected, no patch
        make_case(tmp_path, "perf", category="performance", tests_catch_bug=False),
    ]
    results = [
        result("first", [finding()], patches=[patch("passed", 1)], fix=True),
        result("retry", [finding()], patches=[patch("failed", 3), patch("passed", 2)], fix=True),
        result("failed", [finding()], patches=[patch("failed", 3)], fix=True),
        result("missed", [], fix=True),
        result("perf", [finding("performance")], patches=[patch()], fix=True),  # not counted
    ]
    m = score(results, cases)
    assert m.fix_success == 0.5  # 2 of the 4 test-detectable bugs
    assert m.fix_success_first_attempt == 0.25
    assert m.fix_success_when_detected == pytest.approx(2 / 3)


def test_score_ignores_unknown_cases(tmp_path: Path) -> None:
    m = score([result("gone", [finding()])], [make_case(tmp_path, "a")])
    assert m.cases == 0 and m.accepted.recall is None and m.cost_usd_per_pr is None


# --- Report and commands ----------------------------------------------------------------


def test_report_has_a_column_per_run(tmp_path: Path) -> None:
    cases = [make_case(tmp_path, "a"), make_case(tmp_path, "b", kind="clean")]
    single = score([result("a", [finding()], config="single")], cases)
    graph = score(
        [result("a", [finding()], pre_critic=[finding()], patches=[patch()], fix=True)], cases
    )
    text = report([
        ("single", RunMeta(config="single", fix=False, model=MODEL), single),
        ("graph-fix", RunMeta(config="graph", fix=True, model=MODEL), graph),
    ])  # fmt: skip
    lines = text.splitlines()
    assert lines[0] == "| Metric | single | graph-fix |"
    assert "| Config | single | graph + fix |" in lines
    assert "| Recall, security + logic | 100% | 100% |" in lines
    assert "| Before critic: Recall, security + logic | – | 100% |" in lines
    assert "| Fix success (test-detectable bugs) | – | 100% |" in lines
    assert any(
        line.startswith("| Cost per PR, USD (estimated at paid API rates)") for line in lines
    )


def test_commands_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_graph: list[dict[str, Any]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "run"
    code = evaluation.run_main(
        ["--config", "graph-no-rag", "--cases", "sql_injection", "clean_path_check",
         "--model", MODEL, "--out", str(out)]
    )  # fmt: skip
    assert code == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["done"] == ["clean_path_check", "sql_injection"]

    assert evaluation.report_main([str(out)]) == 0
    table = capsys.readouterr().out
    assert "| Metric | run |" in table and "| Cases (bug / clean) | 2 (1 / 1) |" in table


def test_run_eval_rejects_unknown_case(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        evaluation.run_main(["--config", "single", "--cases", "nope", "--model", MODEL])
    assert "unknown case(s): nope" in capsys.readouterr().err


def test_benchmark_cases_load() -> None:
    assert len(load_cases()) == 20
