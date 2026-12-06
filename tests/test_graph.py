"""Tests for the LangGraph wiring. Reviewers and critic are fakes: no LLM calls."""

import threading
import time
from pathlib import Path
from typing import Any

import pytest

from code_review_pipeline import graph
from code_review_pipeline.graph import max_concurrency_from_env, run_review
from code_review_pipeline.models import Finding, Patch, SimilarChunk
from code_review_pipeline.reviewer import Specialist
from code_review_pipeline.sandbox import SandboxError

DIFF = "any diff text: the fakes never parse it"


def finding(category: str, line: int = 10, explanation: str = "An issue.") -> Finding:
    return Finding(
        file="app/x.py",
        line_start=line,
        line_end=line,
        category=category,
        severity="medium",
        confidence=0.5,
        explanation=explanation,
    )


@pytest.fixture(autouse=True)
def no_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the developer's real .env out of these tests."""
    monkeypatch.setattr(graph, "load_dotenv", lambda: None)
    monkeypatch.delenv("MAX_CONCURRENCY", raising=False)


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Fake specialists (one finding each, two overlapping for security) and critic."""
    log: dict[str, Any] = {"reviewers": [], "critic": None, "active": 0, "peak": 0}
    lock = threading.Lock()

    def fake_review(
        diff_text: str,
        specialist: Specialist,
        model: str | None,
        tool_findings: list[Any],
        repo_context: list[Any],
    ) -> list[Finding]:
        with lock:
            log["reviewers"].append((specialist.name, model))
            log["active"] += 1
            log["peak"] = max(log["peak"], log["active"])
        time.sleep(0.05)  # long enough for parallel calls to overlap
        with lock:
            log["active"] -= 1
        if specialist.name == "security":
            return [finding("security"), finding("security", explanation="Longer: an issue.")]
        return [finding(specialist.name)]

    def fake_critique(
        diff_text: str, findings: list[Finding], min_confidence: float, model: str | None
    ) -> list[Finding]:
        log["critic"] = {"findings": findings, "min_confidence": min_confidence, "model": model}
        return [f.model_copy(update={"confidence": 0.9}) for f in findings]

    monkeypatch.setattr(graph, "review_diff", fake_review)
    monkeypatch.setattr(graph, "critique", fake_critique)
    return log


def test_all_specialists_run_then_dedupe_then_critic(fakes) -> None:
    accepted = run_review(DIFF).findings
    assert sorted(name for name, _ in fakes["reviewers"]) == [
        "logic",
        "performance",
        "security",
        "style",
    ]
    # 5 findings in total; the two overlapping security ones were merged before the critic.
    sent = fakes["critic"]["findings"]
    assert sorted(f.category for f in sent) == ["logic", "performance", "security", "style"]
    assert next(f for f in sent if f.category == "security").explanation == "Longer: an issue."
    assert len(accepted) == 4
    assert all(f.confidence == 0.9 for f in accepted)


def test_model_and_threshold_are_passed_through(fakes) -> None:
    run_review(DIFF, model="gemini/some-model", min_confidence=0.75)
    assert {model for _, model in fakes["reviewers"]} == {"gemini/some-model"}
    assert fakes["critic"]["min_confidence"] == 0.75
    assert fakes["critic"]["model"] == "gemini/some-model"


def test_max_concurrency_caps_parallel_reviewers(fakes) -> None:
    run_review(DIFF, max_concurrency=2)
    assert fakes["peak"] == 2


def test_max_concurrency_comes_from_env(fakes, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAX_CONCURRENCY", "1")
    run_review(DIFF)
    assert fakes["peak"] == 1


def test_max_concurrency_defaults_to_2() -> None:
    assert max_concurrency_from_env() == 2


@pytest.mark.parametrize("bad", ["0", "-1", "two", ""])
def test_invalid_max_concurrency_is_rejected(monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    monkeypatch.setenv("MAX_CONCURRENCY", bad)
    with pytest.raises(ValueError, match="MAX_CONCURRENCY"):
        max_concurrency_from_env()


@pytest.fixture
def fake_fixer(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Replace the fix loop: every finding gets a passed patch; calls are recorded."""
    calls: list[dict[str, Any]] = []

    def fake(finding: Finding, repo: Path, test_cmd: str, model: str | None) -> Patch:
        calls.append({"category": finding.category, "repo": repo, "cmd": test_cmd, "model": model})
        return Patch(finding_id=finding.id, diff="DIFF", attempts=1, status="passed")

    monkeypatch.setattr(graph, "fix_finding", fake)
    return calls


def test_no_repo_means_no_fix_step(fakes, fake_fixer) -> None:
    report = run_review(DIFF)
    assert fake_fixer == []
    assert report.patches == []


def test_with_repo_each_accepted_finding_gets_a_patch(fakes, fake_fixer) -> None:
    repo = Path("/some/repo")
    report = run_review(DIFF, model="gemini/m", repo=repo, test_cmd="python -m pytest -x")
    assert len(fake_fixer) == len(report.findings) == 4
    assert {c["category"] for c in fake_fixer} == {"logic", "performance", "security", "style"}
    assert all(c == fake_fixer[0] | {"category": c["category"]} for c in fake_fixer)
    assert fake_fixer[0]["repo"] == repo
    assert fake_fixer[0]["cmd"] == "python -m pytest -x"
    assert fake_fixer[0]["model"] == "gemini/m"
    assert [p.finding_id for p in report.patches] == [f.id for f in report.findings]


def test_only_findings_the_critic_accepts_are_fixed(fakes, fake_fixer, monkeypatch) -> None:
    def picky_critic(
        diff_text: str, findings: list[Finding], min_confidence: float, model: str | None
    ) -> list[Finding]:
        return [f for f in findings if f.category == "logic"]

    monkeypatch.setattr(graph, "critique", picky_critic)
    report = run_review(DIFF, repo=Path("/some/repo"))
    assert [c["category"] for c in fake_fixer] == ["logic"]
    assert len(report.patches) == 1


def test_sandbox_error_stops_the_run(fakes, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(finding: Finding, repo: Path, test_cmd: str, model: str | None) -> Patch:
        raise SandboxError("docker command not found")

    monkeypatch.setattr(graph, "fix_finding", broken)
    with pytest.raises(SandboxError):
        run_review(DIFF, repo=Path("/some/repo"))


# --- analyze node (Phase 5) -----------------------------------------------------------------

from code_review_pipeline.analyzers import AnalyzerError  # noqa: E402
from code_review_pipeline.models import ToolFinding  # noqa: E402
from code_review_pipeline.sandbox import SandboxError as _SandboxError  # noqa: E402

REAL_DIFF = (
    "--- a/app/x.py\n+++ b/app/x.py\n@@ -1 +1 @@\n-a = 1\n+a = 2\n"
    "--- a/app/gone.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-b = 1\n"
)
BANDIT_HINT = ToolFinding(
    tool="bandit", rule="B608", file="app/x.py", line_start=1, line_end=1,
    severity="medium", message="SQL",
)  # fmt: skip


@pytest.fixture
def code_dir(tmp_path: Path) -> Path:
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "x.py").write_text("a = 2\n")
    return tmp_path


@pytest.fixture
def seen_hints(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    def fake_review(
        diff: str, specialist: Specialist, model: Any, tool_findings: Any, repo_context: Any
    ) -> list:
        seen[specialist.name] = list(tool_findings)
        return []

    monkeypatch.setattr(graph, "review_diff", fake_review)
    monkeypatch.setattr(graph, "critique", lambda diff, findings, m, model: findings)
    return seen


def fake_analyzers(monkeypatch: pytest.MonkeyPatch, bandit: Any, ruff: Any) -> list[tuple]:
    calls: list[tuple] = []

    def make(name: str, outcome: Any) -> Any:
        def run(repo: Path, files: list[str]) -> list[ToolFinding]:
            calls.append((name, repo, files))
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        return run

    monkeypatch.setattr(graph, "run_bandit", make("bandit", bandit))
    monkeypatch.setattr(graph, "run_ruff", make("ruff", ruff))
    return calls


def test_analyzers_run_once_on_changed_python_files(seen_hints, monkeypatch, code_dir) -> None:
    calls = fake_analyzers(monkeypatch, [BANDIT_HINT], [])
    run_review(REAL_DIFF, code_dir=code_dir)
    assert calls == [("bandit", code_dir, ["app/x.py"]), ("ruff", code_dir, ["app/x.py"])]
    assert all(hints == [BANDIT_HINT] for hints in seen_hints.values())  # each picks its own


def test_without_code_dir_no_analyzer_runs(seen_hints, monkeypatch) -> None:
    calls = fake_analyzers(monkeypatch, [BANDIT_HINT], [])
    run_review(REAL_DIFF)
    assert calls == [] and seen_hints["security"] == []


def test_code_dir_defaults_to_the_fix_repo(seen_hints, monkeypatch, code_dir) -> None:
    calls = fake_analyzers(monkeypatch, [], [])
    monkeypatch.setattr(graph, "fix_finding", lambda *a: None)
    run_review(REAL_DIFF, repo=code_dir)
    assert calls[0][1] == code_dir


@pytest.mark.parametrize("error", [AnalyzerError("bad config"), _SandboxError("no docker")])
def test_a_failing_analyzer_does_not_stop_the_review(
    seen_hints, monkeypatch, code_dir, caplog, error
) -> None:
    fake_analyzers(monkeypatch, error, [])
    report = run_review(REAL_DIFF, code_dir=code_dir)
    assert report.findings == [] and seen_hints["security"] == []
    assert "Reviewing without bandit hints" in caplog.text


def test_repo_context_reaches_the_reviewers(monkeypatch: pytest.MonkeyPatch, code_dir) -> None:
    context = [SimilarChunk(path="app/db.py", symbol="run_sql", start_line=1, end_line=2,
                            text="def run_sql(): ...", distance=0.1)]  # fmt: skip
    asked: list[tuple[str, Path | None]] = []
    seen: dict[str, Any] = {}

    def fake_context(diff: str, where: Path | None) -> list[SimilarChunk]:
        asked.append((diff, where))
        return context

    def fake_review(diff: str, specialist: Specialist, model: Any, hints: Any, repo_context: Any):
        seen[specialist.name] = repo_context
        return []

    monkeypatch.setattr(graph, "find_repo_context", fake_context)
    monkeypatch.setattr(graph, "review_diff", fake_review)
    monkeypatch.setattr(graph, "critique", lambda diff, findings, m, model: findings)
    monkeypatch.setattr(graph, "run_bandit", lambda repo, files: [])
    monkeypatch.setattr(graph, "run_ruff", lambda repo, files: [])
    run_review(REAL_DIFF, code_dir=code_dir)
    assert asked == [(REAL_DIFF, code_dir)]  # looked up once, for the whole graph
    assert seen == {name: context for name in ("security", "logic", "performance", "style")}
