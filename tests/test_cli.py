"""Tests for the CLI. The graph and the baseline reviewer are fakes: no LLM calls."""

import io
import logging
from pathlib import Path
from typing import Any

import pytest

from code_review_pipeline import cli, graph
from code_review_pipeline.gateway import LLMResponseError
from code_review_pipeline.models import Finding, Patch, ReviewPayload, ReviewReport
from code_review_pipeline.pr_job import PRJobError, PRJobResult
from code_review_pipeline.reviewer import BASELINE, Specialist
from code_review_pipeline.sandbox import DEFAULT_TEST_CMD, SandboxError

DIFF = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -0,0 +1 @@\n+x = 1\n"

FINDING = Finding(
    file="a.py",
    line_start=1,
    line_end=1,
    category="logic",
    severity="low",
    confidence=0.5,
    explanation="Example.",
)

PATCH = Patch(finding_id=FINDING.id, diff="--- a/a.py\n+++ b/a.py\n", attempts=1, status="passed")


@pytest.fixture
def fake_review(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Replace the graph and the baseline reviewer; record calls and return one finding."""
    calls: list[dict[str, Any]] = []

    def fake_graph(
        diff_text: str,
        model: str | None,
        min_confidence: float,
        repo: Path | None,
        test_cmd: str,
        code_dir: Path | None,
    ) -> ReviewReport:
        calls.append(
            {
                "mode": "graph",
                "diff": diff_text,
                "model": model,
                "min_conf": min_confidence,
                "repo": repo,
                "test_cmd": test_cmd,
                "code_dir": code_dir,
            }
        )
        logging.getLogger("code_review_pipeline.reviewer").warning("a log line")
        patches = [PATCH] if repo is not None else []
        return ReviewReport(findings=[FINDING], patches=patches)

    def fake_single(diff_text: str, specialist: Specialist, model: str | None) -> list[Finding]:
        calls.append({"mode": specialist.name, "diff": diff_text, "model": model})
        return [FINDING]

    monkeypatch.setattr(cli, "run_review", fake_graph)
    monkeypatch.setattr(cli, "review_diff", fake_single)
    return calls


@pytest.fixture
def diff_file(tmp_path: Path) -> Path:
    path = tmp_path / "change.diff"
    path.write_text(DIFF)
    return path


def test_reads_file_and_prints_json_report(fake_review, tmp_path: Path, capsys) -> None:
    diff_file = tmp_path / "change.diff"
    diff_file.write_text(DIFF)
    assert cli.main([str(diff_file)]) == 0
    report = ReviewReport.model_validate_json(capsys.readouterr().out)
    assert report.findings == [FINDING]
    assert fake_review[0]["diff"] == DIFF


def test_reads_stdin_when_no_file_given(fake_review, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(DIFF))
    assert cli.main([]) == 0
    assert fake_review[0]["diff"] == DIFF


def test_model_option_is_passed_through(fake_review, tmp_path: Path) -> None:
    diff_file = tmp_path / "change.diff"
    diff_file.write_text(DIFF)
    cli.main([str(diff_file), "--model", "gemini/pro-model"])
    assert fake_review[0]["model"] == "gemini/pro-model"


def test_missing_file_exits_1_with_message(fake_review, capsys) -> None:
    assert cli.main(["does/not/exist.diff"]) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert err.startswith("error: FileNotFoundError")
    assert fake_review == []


def test_llm_error_is_one_line_without_traceback(monkeypatch, tmp_path: Path, capsys) -> None:
    def broken(diff_text: str, **kwargs: Any) -> list[Finding]:
        raise LLMResponseError("gemini/x reply did not match ReviewerOutput")

    monkeypatch.setattr(cli, "run_review", broken)
    diff_file = tmp_path / "change.diff"
    diff_file.write_text(DIFF)
    assert cli.main([str(diff_file)]) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert err == "error: LLMResponseError: gemini/x reply did not match ReviewerOutput\n"


def test_api_key_is_redacted_from_errors(monkeypatch, tmp_path: Path, capsys) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "secret-test-key")

    def leaky(diff_text: str, **kwargs: Any) -> list[Finding]:
        raise ValueError("request failed for key=secret-test-key")

    monkeypatch.setattr(cli, "run_review", leaky)
    diff_file = tmp_path / "change.diff"
    diff_file.write_text(DIFF)
    assert cli.main([str(diff_file)]) == 1
    err = capsys.readouterr().err
    assert "secret-test-key" not in err
    assert "key=***" in err


def test_stdout_is_pure_json_even_with_logs(fake_review, tmp_path: Path, capsys, caplog) -> None:
    diff_file = tmp_path / "change.diff"
    diff_file.write_text(DIFF)
    cli.main([str(diff_file)])
    ReviewReport.model_validate_json(capsys.readouterr().out)  # fails if a log hit stdout
    assert "a log line" in caplog.text  # the log was emitted, just not on stdout


def test_default_runs_graph_with_default_threshold(fake_review, diff_file: Path) -> None:
    assert cli.main([str(diff_file)]) == 0
    assert fake_review[0]["mode"] == "graph"
    assert fake_review[0]["min_conf"] == 0.6


def test_single_runs_baseline_reviewer(fake_review, diff_file: Path) -> None:
    assert cli.main([str(diff_file), "--single", "--model", "gemini/m"]) == 0
    assert fake_review == [{"mode": BASELINE.name, "diff": DIFF, "model": "gemini/m"}]


def test_min_confidence_is_passed_to_graph(fake_review, diff_file: Path) -> None:
    cli.main([str(diff_file), "--min-confidence", "0.8"])
    assert fake_review[0]["min_conf"] == 0.8


BAD_OPTIONS = [
    ["--min-confidence", "1.5"],
    ["--min-confidence", "x"],
    ["--single", "--min-confidence", "0.7"],
    ["--fix"],  # no --repo
    ["--repo", ".", "--single"],
    ["--repo", "does/not/exist"],
    ["--test-cmd", "pytest"],  # no --fix
    ["--fix", "--repo", ".", "--single"],
    ["--fix", "--repo", "does/not/exist"],
]


@pytest.mark.parametrize("extra", BAD_OPTIONS)
def test_bad_options_exit_2(fake_review, diff_file: Path, extra: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main([str(diff_file), *extra])
    assert exc.value.code == 2
    assert fake_review == []


def test_error_inside_graph_node_reaches_cli(monkeypatch, diff_file: Path, capsys) -> None:
    """A failing specialist inside the real LangGraph run still gives a one-line error."""

    def failing(
        diff_text: str, specialist: Specialist, model: str | None, tool_findings: Any, context: Any
    ) -> list[Finding]:
        raise LLMResponseError("bad reply")

    monkeypatch.setattr(graph, "review_diff", failing)
    monkeypatch.setattr(graph, "load_dotenv", lambda: None)
    monkeypatch.delenv("MAX_CONCURRENCY", raising=False)
    assert cli.main([str(diff_file)]) == 1
    assert capsys.readouterr().err == "error: LLMResponseError: bad reply\n"


def test_without_fix_no_repo_is_passed_and_no_patches(fake_review, diff_file: Path, capsys) -> None:
    assert cli.main([str(diff_file)]) == 0
    assert fake_review[0]["repo"] is None
    assert ReviewReport.model_validate_json(capsys.readouterr().out).patches == []


def test_fix_passes_repo_and_prints_patches(
    fake_review, diff_file: Path, tmp_path: Path, capsys
) -> None:
    argv = [str(diff_file), "--fix", "--repo", str(tmp_path), "--test-cmd", "python -m pytest -x"]
    assert cli.main(argv) == 0
    assert fake_review[0]["repo"] == tmp_path
    assert fake_review[0]["test_cmd"] == "python -m pytest -x"
    report = ReviewReport.model_validate_json(capsys.readouterr().out)
    assert report.patches == [PATCH]


def test_fix_uses_default_test_command(fake_review, diff_file: Path, tmp_path: Path) -> None:
    cli.main([str(diff_file), "--fix", "--repo", str(tmp_path)])
    assert fake_review[0]["test_cmd"] == DEFAULT_TEST_CMD


def test_sandbox_error_is_one_line(monkeypatch, diff_file: Path, tmp_path: Path, capsys) -> None:
    def broken(diff_text: str, **kwargs: Any) -> ReviewReport:
        raise SandboxError("docker command not found: install Docker (e.g. OrbStack)")

    monkeypatch.setattr(cli, "run_review", broken)
    assert cli.main([str(diff_file), "--fix", "--repo", str(tmp_path)]) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert err == "error: SandboxError: docker command not found: install Docker (e.g. OrbStack)\n"


# --- review-pr ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    ["octo/demo#7", "https://github.com/octo/demo/pull/7", "https://github.com/octo/demo/pull/7/"],
)
def test_parse_pr_ref(text: str) -> None:
    assert cli.parse_pr_ref(text) == ("octo/demo", 7)


@pytest.fixture
def fake_pr_job(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake(full_name: str, number: int, **kwargs: Any) -> PRJobResult:
        calls.append({"repo": full_name, "number": number, **kwargs})
        return PRJobResult(
            status="dry_run" if kwargs["dry_run"] else "posted",
            repo=full_name,
            number=number,
            head_sha="a" * 40,
            report=ReviewReport(findings=[FINDING]),
            review=ReviewPayload(body="summary"),
        )

    monkeypatch.setattr(cli, "review_pull_request", fake)
    return calls


def test_review_pr_prints_the_result(fake_pr_job, capsys) -> None:
    assert cli.pr_main(["octo/demo#7"]) == 0
    result = PRJobResult.model_validate_json(capsys.readouterr().out)
    assert result.status == "posted"
    assert fake_pr_job == [
        {"repo": "octo/demo", "number": 7, "model": None, "auto_fix": None,
         "test_cmd": None, "dry_run": False}
    ]  # fmt: skip


def test_review_pr_options(fake_pr_job) -> None:
    argv = ["octo/demo#7", "--no-fix", "--dry-run", "--model", "gemini/m", "--test-cmd", "make t"]
    cli.pr_main(argv)
    call = fake_pr_job[0]
    assert (call["auto_fix"], call["dry_run"], call["model"], call["test_cmd"]) == (
        False, True, "gemini/m", "make t",
    )  # fmt: skip
    cli.pr_main(["octo/demo#7", "--fix"])
    assert fake_pr_job[1]["auto_fix"] is True


@pytest.mark.parametrize(
    "bad",
    [["octo/demo"], ["octo#7"], ["https://example.com/o/r/pull/7"], ["o/r#7", "--fix", "--no-fix"]],
)
def test_review_pr_bad_arguments_exit_2(fake_pr_job, bad: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.pr_main(bad)
    assert exc.value.code == 2
    assert fake_pr_job == []


def test_review_pr_error_hides_github_tokens(monkeypatch, capsys) -> None:
    token = "ghs_" + "A1b2" * 9

    def broken(full_name: str, number: int, **kwargs: Any) -> PRJobResult:
        raise PRJobError(f"git fetch failed: bad credentials {token}")

    monkeypatch.setattr(cli, "review_pull_request", broken)
    assert cli.pr_main(["octo/demo#7"]) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert token not in err and "bad credentials ***" in err


def test_repo_without_fix_feeds_only_the_analyzers(fake_review, diff_file: Path, tmp_path) -> None:
    assert cli.main([str(diff_file), "--repo", str(tmp_path)]) == 0
    assert fake_review[0]["code_dir"] == tmp_path
    assert fake_review[0]["repo"] is None  # no fixing without --fix


def test_graph_run_is_recorded(fake_review, diff_file: Path, monkeypatch, tmp_path: Path) -> None:
    recorded: list[tuple[Any, ReviewReport]] = []
    monkeypatch.setattr(cli, "record_run", lambda run, report: recorded.append((run, report)))
    assert cli.main([str(diff_file), "--model", "gemini/m", "--fix", "--repo", str(tmp_path)]) == 0
    [(run, report)] = recorded
    assert (run.source, run.target, run.model, run.fix) == ("cli", str(tmp_path), "gemini/m", True)
    assert report.findings == [FINDING]


def test_single_baseline_run_is_not_recorded(fake_review, diff_file: Path, monkeypatch) -> None:
    recorded: list[Any] = []
    monkeypatch.setattr(cli, "record_run", lambda run, report: recorded.append(run))
    assert cli.main([str(diff_file), "--single"]) == 0
    assert recorded == []


# --- index-repo -------------------------------------------------------------------------


def test_index_repo_needs_database_url(tmp_path: Path, capsys) -> None:
    assert cli.index_main([str(tmp_path)]) == 1  # conftest sets DATABASE_URL to ""
    assert "DATABASE_URL is not set" in capsys.readouterr().err


def test_index_repo_needs_a_folder(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.index_main([str(tmp_path / "missing")])
    assert exit_info.value.code == 2


def test_index_repo_prints_stats(monkeypatch, tmp_path: Path, capsys) -> None:
    from code_review_pipeline.code_index import IndexStats

    monkeypatch.setenv("DATABASE_URL", "postgresql://example")
    calls: list[tuple[Path, str | None]] = []

    class FakeConn:
        def __enter__(self) -> "FakeConn":
            return self

        def __exit__(self, *exc: object) -> None:
            pass

    def fake_index(conn: object, root: Path, key: str | None) -> IndexStats:
        calls.append((root, key))
        return IndexStats(repo=key or str(root), files=2, skipped_files=0, chunks=5, embedded=5,
                          reused=0)  # fmt: skip

    monkeypatch.setattr(cli, "connect", lambda url: FakeConn())
    monkeypatch.setattr(cli, "index_repo", fake_index)
    assert cli.index_main([str(tmp_path), "--name", "octo/demo"]) == 0
    assert calls == [(tmp_path, "octo/demo")]
    assert '"chunks": 5' in capsys.readouterr().out
