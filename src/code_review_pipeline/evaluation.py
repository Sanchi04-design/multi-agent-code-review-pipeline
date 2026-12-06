"""Run the pipeline on the benchmark and score it.

    run-eval --config graph|graph-no-rag|single [--fix] [--cases NAME ...] [--model M] [--out DIR]
    eval-report RUN_DIR [RUN_DIR ...]

Configurations (the ablations of the README's Results):
    single        the Phase 1 security + logic reviewer, alone (no analyzers, critic or RAG)
    graph-no-rag  the full graph (analyzers, 4 specialists, critic) with RAG off
    graph         the same with repo RAG: each case's repo is indexed before its review

A run is **resumable**. Each case's result is written to ``RUN_DIR/<case>.json`` as soon as
it finishes, and cases that already have a file are skipped. Run the same command again
after a rate limit or a daily quota stops it. ``RUN_DIR/run.json`` records the config,
fix and model, and a rerun with different ones is refused, so results are never mixed.

What a case result holds: the accepted findings, the findings before the critic (graph
only, for the critic ablation), the patches with their attempt counts (for the retry
ablation), the repo context the reviewers got, the usage (calls, tokens, estimated cost)
and the pipeline's run time. Indexing a repo for RAG is done before the timer and the
meter start: it's a one-off per repo, not a per-PR cost.

Cost is estimated at paid API rates from LiteLLM's price table (we run on the free tier).
"""

import argparse
import json
import logging
import math
import os
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, get_args

import openai
import psycopg
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from code_review_pipeline.benchmark import BENCHMARK_DIR, Case, is_hit, load_cases
from code_review_pipeline.code_index import index_repo
from code_review_pipeline.db import DATABASE_URL_ENV, connect, database_url
from code_review_pipeline.gateway import DEFAULT_MODEL_ENV, LLMResponseError
from code_review_pipeline.graph import run_review_detailed
from code_review_pipeline.models import Finding, Patch
from code_review_pipeline.reviewer import BASELINE, review_diff
from code_review_pipeline.sandbox import SandboxError
from code_review_pipeline.usage import Usage, measure

logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).resolve().parents[2] / "eval_results"
COST_LABEL = "estimated at paid API rates"
SECURITY_LOGIC = frozenset({"security", "logic"})

Config = Literal["graph", "graph-no-rag", "single"]
CONFIGS: tuple[str, ...] = get_args(Config)


class EvalError(Exception):
    """The run can't start or can't go on (bad options, mixed results, no database...)."""


class RunMeta(BaseModel):
    """What a results folder holds: one config, fix setting and model."""

    config: Config
    fix: bool
    model: str


class CaseResult(BaseModel):
    """The outcome of one case in one run, saved as ``RUN_DIR/<case>.json``."""

    case: str
    config: Config
    fix: bool
    model: str
    findings: list[Finding]
    pre_critic: list[Finding] | None = None  # graph configs only
    patches: list[Patch] = Field(default_factory=list)
    repo_context: list[str] = Field(default_factory=list)  # "path:symbol" of each chunk
    usage: Usage
    duration_s: float
    finished_at: datetime


# --- Running ----------------------------------------------------------------------------


def resolve_model(model: str | None) -> str:
    load_dotenv()
    resolved = model or os.environ.get(DEFAULT_MODEL_ENV)
    if not resolved:
        raise EvalError(f"no --model given and {DEFAULT_MODEL_ENV} is not set")
    return resolved


@contextmanager
def _rag_off() -> Iterator[None]:
    """Blank DATABASE_URL for the block (an empty value means "no database")."""
    old = os.environ.get(DATABASE_URL_ENV)
    os.environ[DATABASE_URL_ENV] = ""
    try:
        yield
    finally:
        if old is None:
            del os.environ[DATABASE_URL_ENV]
        else:
            os.environ[DATABASE_URL_ENV] = old


def run_case(case: Case, config: Config, fix: bool, model: str) -> CaseResult:
    """Review (and with ``fix``, fix) one case. Errors propagate to the caller."""
    started = time.monotonic()
    with measure() as meter:
        if config == "single":
            findings = review_diff(case.change_diff, BASELINE, model)
            pre_critic, patches, context = None, [], []
        else:
            run = run_review_detailed(
                case.change_diff,
                model=model,
                repo=case.repo if fix else None,
                test_cmd=case.test_cmd,
                code_dir=case.repo,
            )
            findings, pre_critic = run.report.findings, run.pre_critic
            patches = run.report.patches
            context = [f"{c.path}:{c.symbol}" for c in run.repo_context]
    return CaseResult(
        case=case.name,
        config=config,
        fix=fix,
        model=model,
        findings=findings,
        pre_critic=pre_critic,
        patches=patches,
        repo_context=context,
        usage=meter.summary(),
        duration_s=round(time.monotonic() - started, 2),
        finished_at=datetime.now(UTC),
    )


def _write_atomic(path: Path, text: str) -> None:
    """Write via a temporary file, so an interrupted run never leaves half a result."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _check_meta(out_dir: Path, meta: RunMeta) -> None:
    path = out_dir / "run.json"
    if path.exists():
        saved = RunMeta.model_validate_json(path.read_text())
        if saved != meta:
            raise EvalError(
                f"{out_dir} holds results for {saved.model_dump()}, not {meta.model_dump()}; "
                "use another --out folder"
            )
    else:
        _write_atomic(path, meta.model_dump_json(indent=2) + "\n")


def _index(case: Case) -> None:
    """Index the case's repo for RAG (only changed code is embedded again)."""
    url = database_url()
    if url is None:
        raise EvalError("--config graph needs DATABASE_URL (repo RAG); see README, Storage")
    with connect(url) as conn:
        index_repo(conn, case.repo)


class RunSummary(BaseModel):
    done: list[str] = Field(default_factory=list)  # finished in this run
    skipped: list[str] = Field(default_factory=list)  # already had a result
    failed: list[str] = Field(default_factory=list)  # bad model reply: retried on a rerun


def run_eval(
    config: Config,
    fix: bool,
    model: str,
    cases: Sequence[Case],
    out_dir: Path,
    progress: Callable[[str], None] = lambda line: print(line, file=sys.stderr),
) -> RunSummary:
    """Run every case that has no result in ``out_dir`` yet, saving each as it finishes.

    A bad model reply (LLMResponseError) skips that case; an API error (after the
    gateway's retries, e.g. a daily quota) or a broken sandbox stops the run: rerun the
    same command to resume.
    """
    if config == "single" and fix:
        raise EvalError("--fix needs the graph (it runs after the critic), not --config single")
    out_dir.mkdir(parents=True, exist_ok=True)
    _check_meta(out_dir, RunMeta(config=config, fix=fix, model=model))
    summary = RunSummary()
    for i, case in enumerate(cases, start=1):
        path = out_dir / f"{case.name}.json"
        if path.exists():
            summary.skipped.append(case.name)
            continue
        try:
            if config == "graph":
                _index(case)
                result = run_case(case, config, fix, model)
            else:
                with _rag_off():
                    result = run_case(case, config, fix, model)
        except LLMResponseError as e:
            progress(f"[{i}/{len(cases)}] {case.name}: skipped, bad model reply ({e})")
            summary.failed.append(case.name)
            continue
        except (openai.APIError, SandboxError, psycopg.Error) as e:
            raise EvalError(
                f"stopped at {case.name} ({len(summary.done)} case(s) saved this run): "
                f"{type(e).__name__}: {e}. Rerun the same command to resume."
            ) from e
        _write_atomic(path, result.model_dump_json(indent=2) + "\n")
        summary.done.append(case.name)
        hit = case.kind == "bug" and any(is_hit(f, case) for f in result.findings)
        passed = sum(p.status == "passed" for p in result.patches)
        progress(
            f"[{i}/{len(cases)}] {case.name}: {len(result.findings)} finding(s)"
            + (f", {'hit' if hit else 'missed'}" if case.kind == "bug" else "")
            + (f", {passed}/{len(result.patches)} patch(es) passed" if fix else "")
            + f", {result.duration_s:.1f}s, ${result.usage.cost_usd:.4f}"
        )
    return summary


def load_results(out_dir: Path) -> tuple[RunMeta, list[CaseResult]]:
    meta = RunMeta.model_validate_json((out_dir / "run.json").read_text())
    results = [
        CaseResult.model_validate_json(p.read_text())
        for p in sorted(out_dir.glob("*.json"))
        if p.name != "run.json"
    ]
    return meta, results


# --- Scoring ----------------------------------------------------------------------------


def ratio(num: float, den: float) -> float | None:
    return num / den if den else None


def percentile(values: Sequence[float], pct: float) -> float | None:
    """Nearest-rank percentile: the smallest value with at least ``pct``% of values <= it."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(math.ceil(pct / 100 * len(ordered)), 1) - 1]


class DetectionMetrics(BaseModel):
    """Detection quality of one set of findings (accepted, or before the critic)."""

    recall: float | None  # bug cases where a finding reports the seeded bug
    recall_security_logic: float | None  # the same, on security + logic bug cases only
    recall_by_category: dict[str, float | None]
    # Matched findings / all findings on bug cases. A lower bound: an extra finding on a
    # bug case may be a real issue the case didn't plan for.
    precision: float | None
    precision_security_logic: float | None  # security + logic findings on those cases
    fp_per_clean_case: float | None  # findings per clean case (all are false positives)
    fp_per_clean_case_security_logic: float | None


class Metrics(BaseModel):
    cases: int
    bug_cases: int
    clean_cases: int
    accepted: DetectionMetrics
    before_critic: DetectionMetrics | None  # graph configs: the critic ablation
    # Fix (with --fix): share of bug cases the tests can catch where a patch passed the
    # tests (they fail on the bug, so a passing patch fixed it). first_attempt counts only
    # patches that passed on attempt 1: the pipeline without the retry loop.
    fix_success: float | None
    fix_success_first_attempt: float | None
    fix_success_when_detected: float | None  # the same, among detected bug cases
    cost_usd_per_pr: float | None  # estimated at paid API rates
    cost_known: bool
    tokens_per_pr: float | None
    calls_per_pr: float | None
    latency_p50_s: float | None
    latency_p95_s: float | None


def detection(
    findings_by_case: dict[str, list[Finding]], cases: dict[str, Case]
) -> DetectionMetrics:
    bug = [c for c in cases.values() if c.kind == "bug"]
    clean = [c for c in cases.values() if c.kind == "clean"]

    def detected(c: Case) -> bool:
        return any(is_hit(f, c) for f in findings_by_case[c.name])

    def recall(group: list[Case]) -> float | None:
        return ratio(sum(detected(c) for c in group), len(group))

    def precision(group: list[Case], categories: frozenset[str] | None) -> float | None:
        found = [
            (f, c)
            for c in group
            for f in findings_by_case[c.name]
            if categories is None or f.category in categories
        ]
        return ratio(sum(is_hit(f, c) for f, c in found), len(found))

    def fp(categories: frozenset[str] | None) -> float | None:
        count = sum(
            categories is None or f.category in categories
            for c in clean
            for f in findings_by_case[c.name]
        )
        return ratio(count, len(clean))

    sec_logic = [c for c in bug if c.category in SECURITY_LOGIC]
    categories = sorted({str(c.category) for c in bug})
    return DetectionMetrics(
        recall=recall(bug),
        recall_security_logic=recall(sec_logic),
        recall_by_category={k: recall([c for c in bug if c.category == k]) for k in categories},
        precision=precision(bug, None),
        precision_security_logic=precision(sec_logic, SECURITY_LOGIC),
        fp_per_clean_case=fp(None),
        fp_per_clean_case_security_logic=fp(SECURITY_LOGIC),
    )


def score(results: Sequence[CaseResult], all_cases: Sequence[Case]) -> Metrics:
    """Metrics over the cases that have a result (unknown case names are ignored)."""
    known = {c.name: c for c in all_cases}
    results = [r for r in results if r.case in known]
    cases = {r.case: known[r.case] for r in results}
    by_name = {r.case: r for r in results}

    before: DetectionMetrics | None = None
    if results and all(r.pre_critic is not None for r in results):
        before = detection({r.case: r.pre_critic or [] for r in results}, cases)

    fix_success = first_attempt = when_detected = None
    if results and all(r.fix for r in results):
        fixable = [c for c in cases.values() if c.kind == "bug" and c.tests_catch_bug]

        def fixed(c: Case, first_only: bool = False) -> bool:
            return any(
                p.status == "passed" and (p.attempts == 1 or not first_only)
                for p in by_name[c.name].patches
            )

        found = [c for c in fixable if any(is_hit(f, c) for f in by_name[c.name].findings)]
        fix_success = ratio(sum(fixed(c) for c in fixable), len(fixable))
        first_attempt = ratio(sum(fixed(c, True) for c in fixable), len(fixable))
        when_detected = ratio(sum(fixed(c) for c in found), len(found))

    n = len(results)
    return Metrics(
        cases=n,
        bug_cases=sum(c.kind == "bug" for c in cases.values()),
        clean_cases=sum(c.kind == "clean" for c in cases.values()),
        accepted=detection({r.case: r.findings for r in results}, cases),
        before_critic=before,
        fix_success=fix_success,
        fix_success_first_attempt=first_attempt,
        fix_success_when_detected=when_detected,
        cost_usd_per_pr=ratio(sum(r.usage.cost_usd for r in results), n),
        cost_known=all(r.usage.cost_known for r in results),
        tokens_per_pr=ratio(
            sum(r.usage.prompt_tokens + r.usage.completion_tokens for r in results), n
        ),
        calls_per_pr=ratio(sum(r.usage.calls for r in results), n),
        latency_p50_s=percentile([r.duration_s for r in results], 50),
        latency_p95_s=percentile([r.duration_s for r in results], 95),
    )


# --- Report -----------------------------------------------------------------------------


def _pct(value: float | None) -> str:
    return "–" if value is None else f"{value:.0%}"


def _num(value: float | None, fmt: str = "{:.2f}") -> str:
    return "–" if value is None else fmt.format(value)


def _category_recall(category: str) -> Callable[[DetectionMetrics], str]:
    return lambda d: _pct(d.recall_by_category.get(category))


def _detection_rows(prefix: str, get: Callable[[Metrics], DetectionMetrics | None],
                    runs: list[Metrics]) -> list[tuple[str, list[str]]]:  # fmt: skip
    def cell(fn: Callable[[DetectionMetrics], str]) -> list[str]:
        return [fn(d) if (d := get(m)) is not None else "–" for m in runs]

    categories = sorted({k for m in runs if (d := get(m)) for k in d.recall_by_category})
    return [
        (f"{prefix}Recall, security + logic", cell(lambda d: _pct(d.recall_security_logic))),
        (f"{prefix}Precision, security + logic (lower bound)",
         cell(lambda d: _pct(d.precision_security_logic))),
        (f"{prefix}False positives per clean case, security + logic",
         cell(lambda d: _num(d.fp_per_clean_case_security_logic))),
        (f"{prefix}Recall, all categories", cell(lambda d: _pct(d.recall))),
        *[(f"{prefix}Recall, {k}", cell(_category_recall(k))) for k in categories],
        (f"{prefix}Precision, all categories (lower bound)", cell(lambda d: _pct(d.precision))),
        (f"{prefix}False positives per clean case, all categories",
         cell(lambda d: _num(d.fp_per_clean_case))),
    ]  # fmt: skip


def report(runs: Sequence[tuple[str, RunMeta, Metrics]]) -> str:
    """A markdown table with one column per run."""
    metrics = [m for _, _, m in runs]
    rows: list[tuple[str, list[str]]] = [
        ("Config", [f"{meta.config}{' + fix' if meta.fix else ''}" for _, meta, _ in runs]),
        ("Model", [f"`{meta.model}`" for _, meta, _ in runs]),
        ("Cases (bug / clean)", [f"{m.cases} ({m.bug_cases} / {m.clean_cases})" for m in metrics]),
        *_detection_rows("", lambda m: m.accepted, metrics),
    ]
    if any(m.before_critic for m in metrics):
        rows += _detection_rows("Before critic: ", lambda m: m.before_critic, metrics)
    if any(m.fix_success is not None for m in metrics):
        rows += [
            ("Fix success (test-detectable bugs)", [_pct(m.fix_success) for m in metrics]),
            ("Fix success, first attempt only (no retry loop)",
             [_pct(m.fix_success_first_attempt) for m in metrics]),
            ("Fix success when the bug was detected",
             [_pct(m.fix_success_when_detected) for m in metrics]),
        ]  # fmt: skip
    rows += [
        (f"Cost per PR, USD ({COST_LABEL})",
         [_num(m.cost_usd_per_pr, "{:.4f}") + ("" if m.cost_known else " (partial)")
          for m in metrics]),
        ("Tokens per PR", [_num(m.tokens_per_pr, "{:,.0f}") for m in metrics]),
        ("LLM calls per PR", [_num(m.calls_per_pr, "{:.1f}") for m in metrics]),
        ("Latency p50 / p95, s (pipeline run)",
         [f"{_num(m.latency_p50_s, '{:.1f}')} / {_num(m.latency_p95_s, '{:.1f}')}"
          for m in metrics]),
    ]  # fmt: skip
    header = ["Metric", *[name for name, _, _ in runs]]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join([label, *cells]) + " |" for label, cells in rows]
    return "\n".join(lines) + "\n"


# --- Command line -----------------------------------------------------------------------


def run_main(argv: list[str] | None = None) -> int:
    """Entry point of `run-eval`."""
    parser = argparse.ArgumentParser(
        prog="run-eval", description="Run the pipeline on the benchmark (resumable)."
    )
    parser.add_argument("--config", required=True, choices=CONFIGS)
    parser.add_argument("--fix", action="store_true", help="also fix and verify (graph only)")
    parser.add_argument("--cases", nargs="+", metavar="NAME", help="only these cases")
    parser.add_argument("--model", help=f"LiteLLM model string (default: {DEFAULT_MODEL_ENV})")
    parser.add_argument(
        "--out", type=Path, help="results folder (default: eval_results/<config>[-fix])"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    from code_review_pipeline.cli import redact  # here: cli imports a lot we don't need

    cases = load_cases(BENCHMARK_DIR)
    if args.cases:
        unknown = sorted(set(args.cases) - {c.name for c in cases})
        if unknown:
            parser.error(f"unknown case(s): {', '.join(unknown)}")
        cases = [c for c in cases if c.name in args.cases]
    out = args.out or RESULTS_DIR / (args.config + ("-fix" if args.fix else ""))
    try:
        summary = run_eval(args.config, args.fix, resolve_model(args.model), cases, out)
    except EvalError as e:
        print(redact(f"error: {e}"), file=sys.stderr)
        return 1
    print(json.dumps({"results": str(out), **summary.model_dump()}, indent=2))
    return 1 if summary.failed else 0


def report_main(argv: list[str] | None = None) -> int:
    """Entry point of `eval-report`: print the markdown metrics table of one or more runs."""
    parser = argparse.ArgumentParser(
        prog="eval-report", description="Score eval runs; print a markdown table."
    )
    parser.add_argument("runs", nargs="+", type=Path, metavar="RUN_DIR")
    args = parser.parse_args(argv)
    cases = load_cases(BENCHMARK_DIR)
    runs: list[tuple[str, RunMeta, Metrics]] = []
    for run_dir in args.runs:
        if not (run_dir / "run.json").exists():
            parser.error(f"not a results folder (no run.json): {run_dir}")
        meta, results = load_results(run_dir)
        runs.append((run_dir.name, meta, score(results, cases)))
    print(report(runs), end="")
    return 0
