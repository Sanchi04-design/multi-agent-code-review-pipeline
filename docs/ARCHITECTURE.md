# Autonomous Code Review & Fix Pipeline — Final Architecture

Dec 5, 2026 · @Aditya Ruhil

## Overview

The pipeline reviews every pull request with four specialist AI agents, filters their findings through a critic, writes fixes, proves each fix in a sandbox, and posts only verified results back to GitHub. A human always merges.

**Scope**

- Trigger: a GitHub App webhook on PR opened, updated or reopened.
- Output: inline review comments, one summary comment, and verified fixes as suggestion blocks or a separate fix PR.
- Second entry point: the whole pipeline exposed as an MCP server, so developers can run it from Claude Code, Cursor or VS Code before opening a PR.

**Design principles**

1. Tools give ground truth, LLMs reason. Every agent pairs a deterministic analyzer with a model.
2. Precision over recall. A noisy bot gets switched off, so the critic drops low-confidence findings.
3. Nothing is suggested unless it passed tests in a sandbox.
4. PR code is untrusted input. Agents never get write access outside the sandbox.
5. Tools sit behind MCP so new reviewers and languages plug in without touching the orchestrator.

## System diagram

&#91;embedded content: end-to-end pipeline · 2 entry points, 4 reviewers, MCP tool layer\]

A PR webhook or an IDE call through codereview-mcp starts a run. Four reviewers work in parallel, the critic filters their findings, and the fixer's patches loop through the sandbox until they pass or hit three attempts. Every agent reaches its tools through the MCP servers at the bottom.

## Components

Eight layers run in order. Each layer below gives its job, how it works, and its key rule.

### 1. Ingestion

- A **GitHub App** with scoped per-repo permissions subscribes to `pull_request` events.
- A **FastAPI webhook service** verifies the HMAC signature, enqueues a job (Celery + Redis) and returns 200 immediately, because GitHub times out slow webhooks.
- A **worker** picks up the job and pulls the diff, changed files and repo metadata through the GitHub MCP server.
- Rule: one job per PR head SHA. A new push cancels the older run.

### 2. Context builder

- **tree-sitter** parses changed files and extracts the enclosing function or class for each hunk.
- A **code index** adds callers and callees of every changed function.
- **Repo RAG**: function-level chunks embedded in pgvector supply similar code and team conventions.
- **Repo config** (`.reviewbot.yml`): severity threshold, ignored paths, test command, auto-fix on or off.
- Output: one `ContextPack` per PR, capped by a token budget.

### 3. Orchestrator

- **LangGraph** state graph with a typed shared state, parallel fan-out, conditional edges and checkpointing.
- Nodes: build\_context → \[4 reviewers in parallel\] → aggregate → fix → verify → (retry or publish).
- Agents talk through the shared state, not through MCP. MCP is only for tools.

### 4. Specialist reviewers (parallel)

| Agent | Deterministic tools (via MCP) | LLM's job | Model tier |
| --- | --- | --- | --- |
| Security | Semgrep, Bandit, gitleaks | Judge exploitability; find injection, auth, SSRF issues tools miss | Strong |
| Logic / bugs | AST queries, mypy / pyright | Off-by-one, null handling, races, wrong edge cases | Strong |
| Performance | Complexity metrics, N+1 query detection | Wasteful loops, needless I/O, memory growth | Mid |
| Style | Ruff, ESLint, Checkstyle | Readability and naming against repo conventions from RAG | Cheap |

Every reviewer returns a list of `Finding` objects as structured output.

### 5. Aggregator + critic

- **Deduplicate** findings that overlap on the same lines; keep the richest explanation.
- **Critic LLM** challenges each finding against the context and sets a confidence score.
- **Filter**: post only findings at or above the repo's severity and confidence thresholds; send only fixable ones to the fixer.

### 6. Fixer agent

- Writes one **unified diff** per accepted finding, never a whole-file rewrite.
- Input: the finding, surrounding code and related tests.
- Guardrails: max lines changed per patch, edits only inside files the PR touched, never CI config, lockfiles or secrets.

### 7. Sandbox verifier

- Applies patches in a **throwaway Docker container**: no network, CPU, memory and time limits, read-only repo mount plus a scratch layer.
- Runs build, existing tests, linters and the security scan again.
- On failure, the error log returns to the fixer. Max **3 attempts**; a patch that still fails is dropped and its finding is posted as a comment only.
- Optional: a test-writer agent adds a regression test per fix.

### 8. Publishing

- **Inline comments** on exact lines through the GitHub Review API, plus one summary comment with counts by severity.
- **Verified fixes** as one-click suggestion blocks, or a separate fix PR against the feature branch.
- The pipeline never pushes to protected branches. A human merges.

## MCP layer

MCP is used in two directions: the agents consume tools through MCP servers, and the pipeline itself is published as an MCP server. Agent-to-agent communication stays in LangGraph state.

### Tool servers the agents consume

| MCP server | Exposes | Used by | Permissions |
| --- | --- | --- | --- |
| GitHub MCP (official) | Read PR, diff, files; post review; open PR | Ingestion, Publishing | Token scoped to pull requests and contents on the installed repos only |
| `code-index-mcp` (custom) | `get_symbol`, `find_callers`, `search_similar` | Context builder, all reviewers | Read-only |
| `static-analysis-mcp` (custom) | `run_semgrep`, `run_linter`, `run_type_check` | Reviewers | Read-only, runs in sandbox |
| `sandbox-mcp` (custom) | `apply_patch`, `run_tests`, `get_logs` | Fixer, Verifier | No network, no host filesystem, per-run container |

Adding a language means adding or extending a tool server, for example Checkstyle for Java, with no orchestrator change.

### Pipeline exposed as an MCP server

`codereview-mcp` wraps the whole graph so any MCP client can call it:

- `review_diff(diff, repo_path)` → findings for local, uncommitted changes.
- `review_pr(pr_url)` → findings for an open PR.
- `propose_fix(finding_id)` → a verified patch.
- `explain_finding(finding_id)` → a longer explanation with references.

Transport: stdio for local IDE use, streamable HTTP with OAuth for the hosted version.

### MCP security rules

- Treat code, comments and PR text as untrusted. Prompt injection in a code comment must not reach a write tool.
- Only the Publishing step holds the GitHub write scope; reviewers get read-only tools.
- Every tool call is logged with its arguments and result for audit.

## Data model

All agents exchange Pydantic objects through one LangGraph state; Postgres stores every run for audit and evaluation.

```python
class Finding(BaseModel):
    id: str
    file: str
    line_start: int
    line_end: int
    category: Literal["security", "logic", "performance", "style"]
    severity: Literal["low", "medium", "high", "critical"]
    confidence: float          # set by the critic, 0-1
    explanation: str
    suggested_fix: str | None
    source_tool: str | None    # e.g. "semgrep:python.sqli"

class Patch(BaseModel):
    finding_id: str
    diff: str                  # unified diff
    attempts: int
    status: Literal["pending", "passed", "failed"]

class ReviewState(TypedDict):
    pr: PRMeta
    context: ContextPack
    findings: Annotated[list[Finding], operator.add]  # merged from parallel reviewers
    accepted: list[Finding]
    patches: list[Patch]
    test_result: TestResult | None
    attempts: int
```

**Postgres tables**

| Table | Holds |
| --- | --- |
| `repos` | Installation id, config, language |
| `review_runs` | PR, head SHA, status, cost, latency |
| `findings` | Every finding, posted or filtered, with confidence |
| `patches` | Diffs, attempts, test outcome |
| `feedback` | Reactions, suggestion applied yes/no, per finding |
| `code_chunks` | Function-level embeddings (pgvector) for RAG |

## Cross-cutting concerns

Five services wrap every layer: model access, tracing, storage, security and the feedback loop.

| Concern | Approach |
| --- | --- |
| LLM gateway | LiteLLM wrapper: routes cheap models to style, strong models to security and logic; retries, response caching, per-PR token budget |
| Observability | Langfuse traces per agent and tool call: tokens, cost, latency, inputs and outputs |
| Queue and workers | Celery + Redis; job dedupe by head SHA; cancel stale runs |
| Storage | Postgres + pgvector (see Data model) |
| Secrets | GitHub App private key and model keys in a secrets manager, never in the sandbox |
| Security | Sandboxed execution, read-only tools for reviewers, prompt-injection filtering on code comments, write scope only in Publishing |
| Feedback loop | Thumbs up/down and applied suggestions feed precision metrics and few-shot examples for each agent |
| Dashboard (optional) | Next.js or Streamlit: runs, findings by category, acceptance rate, cost per PR |

## Evaluation

The pipeline is judged on a benchmark of real bug-fix commits: revert each fix, run the pipeline, and check whether it finds and repairs the bug.

**Benchmark**

- Source: SWE-bench-style datasets plus bug-fix commits scraped from popular open-source repos.
- Each case: the buggy diff, the known fix, the repo's test suite.
- Add clean PRs with no bug to measure false positives.

**Metrics**

| Metric | Definition |
| --- | --- |
| Detection recall | Share of seeded bugs flagged on the right lines |
| Precision | Share of posted findings that are real issues |
| Fix success rate | Share of fixes that pass the test suite |
| False-positive rate | Findings posted on clean PRs |
| Cost per PR | Model spend per review run |
| Latency | Webhook to published review, p50 and p95 |

**Ablations to report**

- Single agent vs four specialists.
- With vs without the critic.
- With vs without repo RAG context.
- With vs without the sandbox retry loop.

## Tech stack and deployment

Python end to end, Docker Compose first, Kubernetes later.

| Layer | Choice |
| --- | --- |
| Language | Python 3.12 |
| API / webhook | FastAPI |
| Orchestration | LangGraph + Pydantic |
| MCP | Official MCP Python SDK (FastMCP) for custom servers; GitHub MCP server |
| Models | Claude and GPT models via LiteLLM |
| Queue | Celery + Redis |
| Database | Postgres + pgvector |
| Code parsing | tree-sitter |
| Analyzers | Semgrep, Bandit, gitleaks, Ruff, mypy, ESLint |
| Sandbox | Docker (later E2B or Firecracker) |
| Observability | Langfuse |
| CI | GitHub Actions |

**Repo layout**

```
code-review-pipeline/
├── api/                 # FastAPI webhook + health
├── worker/              # Celery tasks
├── graph/
│   ├── state.py         # ReviewState, Finding, Patch
│   ├── build.py         # LangGraph wiring
│   └── nodes/           # context, reviewers, aggregator, fixer, verifier, publisher
├── agents/prompts/      # one prompt file per agent
├── mcp_servers/
│   ├── code_index/
│   ├── static_analysis/
│   ├── sandbox/
│   └── codereview/      # pipeline exposed as MCP
├── llm/gateway.py       # LiteLLM routing + budgets
├── db/                  # models + migrations
├── eval/                # benchmark runner + metrics
├── dashboard/
└── docker-compose.yml
```

**Deployment**

- Local: `docker-compose up` runs api, worker, Redis, Postgres, Langfuse and the MCP servers.
- Hosted: api and workers on a small cloud VM or Kubernetes; sandbox containers on a separate, locked-down node.

## Build roadmap

Six phases, each ending in something that runs. Move on only when the exit check passes.

1. **MVP CLI**: one reviewer agent on a local diff, findings printed as JSON.
   - Exit: catches a seeded SQL injection and an off-by-one bug.
2. **Multi-agent graph**: four specialists in parallel plus the aggregator and critic in LangGraph.
   - Exit: deduped findings with confidence scores; fewer false positives than the single agent.
3. **Fix and verify**: fixer agent, Docker sandbox, retry loop.
   - Exit: verified patches that pass the repo's tests.
4. **GitHub integration**: GitHub App, webhook, queue, inline comments and fix PRs.
   - Exit: a real PR on a test repo gets reviewed end to end.
5. **MCP and context**: move tools behind MCP servers, add repo RAG, publish `codereview-mcp`, add Langfuse and the feedback store.
   - Exit: `review_diff` works from Claude Code or Cursor.
6. **Evaluation and write-up**: benchmark, metrics, ablations, README with results and an architecture diagram.
   - Exit: published numbers for precision, fix success rate and cost per PR.
