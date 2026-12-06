# User guide

Everything needed to set up and run each part of the pipeline. The [README](../README.md)
has the overview and the results; [ARCHITECTURE.md](ARCHITECTURE.md) has the design.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                 # create .venv and install dev tools
cp .env.example .env    # then put your GEMINI_API_KEY in .env
docker build -t code-review-sandbox sandbox/   # sandbox image (tests, Ruff, Bandit);
                                                # rebuild after sandbox/Dockerfile changes
```

The sandbox needs Docker (e.g. OrbStack or Docker Desktop). It is the only place code under
review is ever executed: no network, no host environment variables or `.env`, a non-root user,
a read-only copy of the repo, and CPU, memory, process and time limits.

## Usage

```bash
git diff | uv run review                      # review your uncommitted changes
uv run review examples/off_by_one.diff
uv run review some.diff --min-confidence 0.8  # stricter critic
uv run review some.diff --single              # Phase 1 baseline: one security + logic reviewer
uv run review some.diff --repo PATH           # + Ruff/Bandit hints from the checkout at PATH
uv run review some.diff --fix --repo PATH     # also fix each finding, verified in the sandbox
uv run review some.diff --fix --repo PATH --test-cmd "python -m pytest -q tests/unit"
uv run review examples/off_by_one.diff --fix --repo examples/demo_repo \
    --test-cmd "python -m pytest -q tests/test_pagination.py"   # try it on the demo repo
```

By default `review` runs four specialist reviewers (security, logic, performance, style),
merges duplicate findings, and lets a critic score each one; findings below 0.6 are dropped.
`MAX_CONCURRENCY` in `.env` limits how many reviewer calls run at once (default 2).

With `--fix`, each accepted finding (one at a time) goes to a fixer agent that proposes a
small edit; the edit is applied to a copy of the repo at `PATH` (the checkout the diff's file
paths are relative to) and the repo's tests run in the Docker sandbox (default command
`python -m pytest -q`). After the tests pass, Ruff and Bandit are run again on the patched file; a patch that adds a
problem the file didn't have is not accepted. Failed tests and new analyzer problems are fed
back to the fixer, up to 3 attempts. Each patch is reported as `passed` or `failed`; findings
are reported either way. Your repo is never modified.

Prints `{"findings": [...], "patches": [...]}` as JSON on stdout (`patches` is empty
without `--fix`); warnings and errors go to stderr.

## GitHub App

The pipeline talks to GitHub as a GitHub App. Create your own (Settings → Developer settings →
GitHub Apps → New GitHub App):

- **Webhook:** untick "Active" for now; turn it on in "Automatic reviews" below.
- **Repository permissions:** Pull requests: Read and write · Contents: Read-only ·
  Metadata: Read-only. Nothing else.
- **Where can it be installed:** Only on this account.
- After creating it: note the **App ID**, generate a **private key** (a `.pem` download) and
  move it somewhere outside this repo, then **Install App** on your test repo only.
- Put `GITHUB_APP_ID` and `GITHUB_PRIVATE_KEY_PATH` in `.env` (see `.env.example`).

Then review a pull request on a repo where the App is installed:

```bash
uv run review-pr OWNER/REPO#12 --dry-run   # build the review and print it; post nothing
uv run review-pr OWNER/REPO#12             # review, fix, verify, and post one review
uv run review-pr https://github.com/OWNER/REPO/pull/12 --no-fix
```

`review-pr` fetches only the PR's head commit into a temp folder (deleted afterwards), runs
the review graph with fixes (`AUTO_FIX`, `PR_TEST_CMD` in `.env`; tests run only in the
sandbox), and posts one review: a summary, inline comments, and one-click suggestions for
fixes whose tests passed. If someone pushes while it runs, it doesn't post the stale review.
Progress goes to stderr; the result is printed as JSON.

### Automatic reviews (webhook)

When a PR is opened, updated or reopened, GitHub sends an event to the webhook server, which
queues a job; a worker runs the same review as `review-pr` and posts it. Four terminals:

```bash
# 1. Redis, the job queue (once; `docker start crp-redis` later)
docker run -d --name crp-redis -p 127.0.0.1:6379:6379 redis:7-alpine

# 2. The worker: runs one review at a time
uv run celery -A code_review_pipeline.tasks worker --loglevel=info --concurrency=1

# 3. The webhook server (needs GITHUB_WEBHOOK_SECRET in .env)
uv run uvicorn code_review_pipeline.webhook:create_app --factory --port 8000

# 4. Forward GitHub's events to your laptop (open https://smee.io/new for a channel URL)
npx smee-client --url https://smee.io/YOUR_CHANNEL --target http://localhost:8000/webhook
```

In the GitHub App's settings: tick **Webhook → Active**, set the **Webhook URL** to your smee
channel URL and the **Webhook secret** to the same value as `GITHUB_WEBHOOK_SECRET`, then
under **Permissions & events → Subscribe to events** tick **Pull request**.
The App's **Advanced** tab lists every delivery and its response (202 = queued,
401 = wrong secret).

### Phase 4 exit check

1. Build the test repo locally (runs git only; nothing is pushed):
   `scripts/make_phase4_test_repo.sh ~/crp-phase4-test`
2. Create an **empty** repo on GitHub (e.g. `crp-phase4-test`), then push all three branches:
   `cd ~/crp-phase4-test && git remote add origin https://github.com/YOU/crp-phase4-test.git && git push -u origin main sql-injection off-by-one`
3. Install the GitHub App on that repo (App settings → Install App → only this repo).
4. Start Redis, the worker, the webhook server and smee ("Automatic reviews" above).
5. Open two PRs into `main`: `sql-injection` and `off-by-one`. Within a few minutes each
   gets a review: a summary and an inline comment with a suggestion block on the bug.
6. Push a new commit to the `sql-injection` PR (e.g. a line in README.md): it gets a fresh
   review on the new commit.
7. Put `PHASE4_REPO`, `PHASE4_SQL_PR` and `PHASE4_OFF_BY_ONE_PR` in `.env`, then read the
   reviews back (GitHub reads only, no LLM calls; keep the webhook server running for the
   bad-signature check): `uv run pytest -m live -k phase4 -s`

## Use it from Claude Code (MCP)

`codereview-mcp` is an MCP server with one tool, `review_diff`: it reviews a repository's
uncommitted changes (or a diff you give it) and can verify fixes in the sandbox (`fix`, off by
default). Register it once for all your projects (use this repo's absolute path):

```bash
claude mcp add --scope user codereview -- uv run --directory /path/to/code-review-pipeline codereview-mcp
```

Then, in Claude Code in any git repo: "review my uncommitted changes with the codereview
tool". Reviews take a minute or so (several Gemini calls); untracked files are not included.

The analyzers are an MCP server too (`run_ruff`, `run_bandit`, run in the sandbox):

```bash
claude mcp add --scope user static-analysis -- uv run --directory /path/to/code-review-pipeline static-analysis-mcp
```

Whenever the code is available (`--repo`, `review-pr`, `review_diff`), the review runs Ruff and
Bandit on the changed files first and gives their results to the style and security
reviewers as hints; findings based on them name the rule in `source_tool` (e.g.
`bandit:B608`). Without Docker the review still runs, just without these hints.

### Phase 5 exit check

1. Automated, over real stdio (starts `codereview-mcp` the way an IDE does; one review, up to 5
   Gemini calls): `uv run pytest -m live -k "phase5 and not phase5b" -s`. It passes if the server lists
   `review_diff` and the call reports the seeded SQL injection in an uncommitted change.
2. From Claude Code (manual):
   ```bash
   claude mcp add --scope user codereview -- uv run --directory /path/to/code-review-pipeline codereview-mcp
   scripts/make_phase4_test_repo.sh ~/crp-mcp-check
   cd ~/crp-mcp-check && git checkout sql-injection -- app/users.py && claude
   ```
   Run `/mcp` to see `codereview` connected, then ask: "review my uncommitted changes with
   the codereview tool". Expect a `review_diff` call (Claude Code asks you to allow it) and a
   security finding on `app/users.py` lines 13-14 (SQL built with an f-string). If the call
   times out, start Claude Code with a longer tool timeout, e.g. `MCP_TOOL_TIMEOUT=300000 claude`.

## Storage (optional)

With `DATABASE_URL` set, every graph review (`review`, `review-pr`, `review_diff`) is saved to
Postgres: the run (source, target, model, fix on/off, duration), its findings and its patches.
Without it nothing is stored, and a database that is down never fails a review (a warning is
logged). The image includes pgvector, which the code index will use.

```bash
docker run -d --name crp-postgres -e POSTGRES_USER=crp -e POSTGRES_PASSWORD=choose-a-password \
  -e POSTGRES_DB=crp -p 127.0.0.1:5432:5432 -v crp-pgdata:/var/lib/postgresql/data pgvector/pgvector:pg17
```

Then put `DATABASE_URL=postgresql://crp:choose-a-password@localhost:5432/crp` in `.env`. The
tables are created on first use. To look at what was saved:

```bash
docker exec -it crp-postgres psql -U crp -c "SELECT id, created_at, source, target, model, duration_ms FROM review_runs ORDER BY id DESC LIMIT 5"
```

### Code index (for repo RAG)

`index-repo` splits a repo's Python files into one chunk per function or method (with
Python's `ast`, which reads the code but never runs it), embeds each chunk with
`gemini/gemini-embedding-001` (768 numbers per chunk) and stores them in the `code_chunks`
table. Needs `DATABASE_URL`. Running it again embeds only functions that changed.

```bash
uv run index-repo examples/demo_repo
```

It prints what it did: for the demo repo `"files": 5, "chunks": 17, "embedded": 17,
"reused": 0`; a second run shows `"embedded": 0, "reused": 17`. The index is stored under the folder's
absolute path (`--name owner/repo` to choose the key).

When a review has the code (`--repo`, `review_diff`) and that folder is indexed, the
`context` step embeds the functions the diff changes and gives the logic and style
reviewers the 3 most similar functions from the rest of the repo, inside `<repo_context>`
(the changed function's own old version is left out, and at most one test). Re-index after
big changes; a stale index only makes the context less relevant. Without `DATABASE_URL` or
an index, reviews are exactly as before. PR reviews use a temporary checkout, so they get
no repo context yet.

## Tracing with Langfuse (optional)

With `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` in `.env` (and `LANGFUSE_HOST` if your
project is in the EU region), every review becomes one Langfuse trace called `review`, with
one entry per LLM call named after its agent (`security`, `logic`, `performance`, `style`,
`critic`, `fixer`, `repo-context`): its prompt, reply, tokens, cost and latency. Without the
keys nothing is sent. With them, the code under review goes to Langfuse inside the prompts.

1. Create a free project at [langfuse.com](https://langfuse.com), then Settings → API Keys.
2. Put the two keys (and the host shown there) in `.env`.
3. Run a review and open Tracing in the Langfuse project:
   ```bash
   uv run review examples/sql_injection.diff --repo examples/demo_repo
   ```

### Phase 5b exit check

1. Repo RAG in a real review (indexes `examples/demo_repo` into a throwaway database, then
   reviews `examples/sql_injection.diff`; about 2 embedding requests and up to 5 review
   calls). Create the test database once, then run:
   ```bash
   docker exec crp-postgres createdb -U crp crp_test
   TEST_DATABASE_URL=postgresql://crp:YOUR-PASSWORD@localhost:5432/crp_test uv run pytest -m live -k phase5b -s
   ```
   It passes if the logic and style reviewers got other functions of `app/users.py` (not
   the changed one, at most one test) inside `<repo_context>` and the SQL injection is
   still found.
2. The Langfuse trace (by hand): with the Langfuse keys in `.env` (see "Tracing with
   Langfuse") and the demo repo indexed in your main database (`uv run index-repo
   examples/demo_repo`), run
   `uv run review examples/sql_injection.diff --repo examples/demo_repo`, then open
   Tracing in your Langfuse project. Expect one new trace called `review` holding
   `repo-context`, `security`, `logic`, `performance`, `style` and `critic`, each with its
   input, output, tokens and latency; the `logic` input ends with `<repo_context>`.

## Benchmark (Phase 6)

`benchmark/cases/<name>/` holds small self-contained Python repos, each with a change to
review: `repo/` (the code after the change), `change.diff`, `case.json` (bug or clean; for
a bug, its category, file and lines) and, for bug cases, `fix.diff` (the known fix). A bug
case's tests fail on `repo/` and pass with `fix.diff`; a clean case's tests pass. The cases
are curated from common bug patterns, not mined from real projects: 14 bug cases (6
security: SQL and shell injection, path traversal, pickle, a dropped permission check, a
hard-coded secret; 6 logic: off-by-one, wrong comparison, None handling, mutable default,
early return in a loop, integer division; 2 performance: an N+1 query and a quadratic
dedupe, which tests can't show, so they are scored on detection only) and 6 clean cases,
5 of them written to look suspicious. To add a case, write a
spec folder (`case.json`, `before/`, `after/`, optional `fixed/`) and run:

```bash
uv run python scripts/make_benchmark_case.py path/to/spec
```

Check every case (format; then the tests in the sandbox):

```bash
uv run pytest tests/test_benchmark.py
uv run pytest -m docker -k benchmark
```

### Running the evaluation

```bash
uv run run-eval --config single|graph-no-rag|graph [--fix] [--cases NAME ...] [--model M] [--out DIR]
uv run eval-report RUN_DIR [RUN_DIR ...]   # markdown table, one column per run
```

`run-eval` saves each case's result to `eval_results/<config>[-fix]/<case>.json` as soon as
it finishes and skips cases that already have one, so after a rate limit or a daily quota
stops a run, run the same command again to resume. A folder holds one config, fix setting
and model (`run.json`); mixing is refused. `graph` needs `DATABASE_URL` and indexes each
case's repo first; `graph-no-rag` turns RAG off for the run.

## Checks

```bash
uv run pytest
uv run ruff check .
uv run mypy
```

Tests that call the real Gemini API or start real containers are excluded by default.
Run them on purpose:

```bash
uv run pytest -m live -k exit_check -s   # Phase 1 exit check: 3 calls
uv run pytest -m live -k phase2 -s       # Phase 2 exit check: graph vs baseline, up to 36 calls
uv run pytest -m live -k phase3 -s       # Phase 3 exit check: fix + verify on examples/demo_repo,
                                         #   ~10-25 calls, needs Docker and the sandbox image
uv run pytest -m live -k phase4 -s       # Phase 4 exit check: read back reviews on real PRs
                                         #   (see "Phase 4 exit check"; GitHub reads only)
uv run pytest -m live -k "phase5 and not phase5b" -s   # Phase 5 exit check: review_diff over MCP stdio
uv run pytest -m live -k phase5b -s      # Phase 5b exit check: repo RAG (needs TEST_DATABASE_URL)
uv run pytest -m docker                  # sandbox checks: real containers, no API calls
TEST_DATABASE_URL=postgresql://... uv run pytest -m postgres   # storage SQL on a THROWAWAY database
```
