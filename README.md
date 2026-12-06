# Autonomous Code Review & Fix Pipeline

Multi-agent AI code review that finds issues in a pull request, writes fixes, verifies them
in a Docker sandbox and posts only verified results.

- **Four specialist reviewers** (security, logic, performance, style) run in parallel in
  LangGraph, with Ruff and Bandit hints and similar code from the repo (RAG, pgvector).
- **A critic** scores each finding and drops weak ones.
- **A fixer** proposes a small edit per finding; it is accepted only if the repo's tests pass
  in the sandbox and Ruff/Bandit report nothing new (up to 3 attempts).
- **Runs as** a GitHub App (webhook → queue → one review with one-click suggestions), a CLI,
  or an MCP tool inside Claude Code. Optional Postgres storage and Langfuse tracing.

Code under review is untrusted: it only ever runs inside the sandbox (no network, read-only,
non-root). Built with Python 3.12, LangGraph, LiteLLM (Gemini), FastAPI, Celery + Redis,
Postgres + pgvector, Docker and the MCP Python SDK.

## Architecture

```mermaid
flowchart TD
    PR["GitHub pull request"] -->|webhook, HMAC-checked| WH["FastAPI webhook"]
    WH --> Q["Celery + Redis queue<br/>(one job per head commit)"]
    Q --> JOB["PR job: fetch the PR head into a temp checkout"]
    CLI["review CLI"] --> A
    MCP["codereview-mcp<br/>(Claude Code)"] --> A
    JOB --> A

    subgraph G["LangGraph review"]
        A["analyze: Ruff + Bandit"] --> C["context: repo RAG<br/>(similar code from pgvector)"]
        C --> S["security"] & L["logic"] & P["performance"] & ST["style"]
        S & L & P & ST --> AG["aggregate: dedupe"]
        AG --> CR["critic: score, drop below 0.6"]
        CR -->|"--fix"| FX["fixer: one search-and-replace edit"]
        FX --> V{"tests pass and no new<br/>Ruff/Bandit problem?"}
        V -->|"no, up to 3 attempts"| FX
    end

    A -.->|runs in| SB[("Docker sandbox<br/>no network, read-only, non-root")]
    V -.->|runs in| SB
    C -.-> DB[("Postgres + pgvector<br/>code index, saved reviews")]
    CR --> OUT["report: findings + verified patches"]
    V -->|yes / gave up| OUT
    OUT --> PUB["publisher: one GitHub review,<br/>suggestion blocks for passed patches"]
    G -.->|one trace per review| LF["Langfuse"]
```

## Results

One run of each configuration on a 20-case benchmark (14 seeded bugs: 6 security, 6 logic,
2 performance; 6 clean changes), Gemini 3.5 Flash-Lite, Dec 2026.

| | Single reviewer | Graph, no RAG | Graph + RAG + fix |
|---|---|---|---|
| Recall (all 14 bugs) | 86% | 93% | **100%** |
| Precision, security + logic (lower bound) | 92% | 79% | 86% |
| Security/logic false positives on clean changes | 0 | 0 | 0 |
| Fix success (12 bugs the tests can catch) | – | – | **92%** |
| Cost per PR (estimated at paid API rates) | $0.0004 | $0.0019 | **$0.0028** |
| Latency p50 | 1.2 s | 4.1 s | 12.1 s |

What we learned:

- The specialists catch bugs a single security + logic reviewer can't (both performance
  bugs), at about 5× the cost, which is still well under a cent per PR.
- The critic never removed a false positive here, and once dropped a real bug.
- The retry loop didn't matter: every successful bug fix passed on its first attempt.
- One run per configuration can't show whether RAG helps.
- The one failed fix was actually correct: Bandit reports new low-severity warnings for the
  safer `subprocess` call, and our analyzer check rejected it.

Limits: a small, hand-written benchmark (not real commits), one run each with no confidence
intervals, and p95 latency dominated by free-tier rate-limit waits. Full table:
[eval_results/report.md](eval_results/report.md); how it was run:
[docs/GUIDE.md](docs/GUIDE.md#benchmark-phase-6).

## Quick start

Needs [uv](https://docs.astral.sh/uv/) and Docker.

```bash
uv sync
cp .env.example .env                           # then add your GEMINI_API_KEY
docker build -t code-review-sandbox sandbox/   # the sandbox image

git diff | uv run review                       # review your uncommitted changes
uv run review examples/off_by_one.diff --fix --repo examples/demo_repo   # review + verified fix
```

The output is JSON: `{"findings": [...], "patches": [...]}`.

**More in [docs/GUIDE.md](docs/GUIDE.md):** the GitHub App and automatic PR reviews, the MCP
server for Claude Code, Postgres storage and the code index (RAG), Langfuse tracing, the
benchmark and evaluation, and the test commands.

## Tests

```bash
uv run pytest && uv run ruff check . && uv run mypy
```

Tests never call a real LLM. Live, Docker and Postgres tests are opt-in (see the guide).
