#!/usr/bin/env bash
# Build a local git repo for the Phase 4 exit check. Nothing is pushed: you push it yourself.
#
#   scripts/make_phase4_test_repo.sh ~/crp-phase4-test
#
# main            correct code (parameterised query, slice pagination) + tests: all pass
# sql-injection   one commit: app/users.py becomes examples/demo_repo/app/users.py (the bug)
# off-by-one      one commit: app/pagination.py becomes examples/demo_repo/app/pagination.py
#
# One PR per bug: each fix is tested alone against the whole test suite, so a PR with both
# bugs could never get a passing fix (the other bug's tests would still fail).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEMO="$ROOT/examples/demo_repo"
DEST="${1:?usage: $0 TARGET_DIR (must not exist yet)}"
if [ -e "$DEST" ]; then
  echo "error: $DEST already exists" >&2
  exit 1
fi

mkdir -p "$DEST/app" "$DEST/tests"
cd "$DEST"
git init -q -b main

cp "$DEMO/app/__init__.py" app/
cp "$DEMO/tests/test_users.py" "$DEMO/tests/test_pagination.py" tests/
printf '__pycache__/\n.pytest_cache/\n' > .gitignore
cat > README.md <<'MD'
# Phase 4 test repo

A tiny app for testing the code review pipeline's GitHub App. The branches `sql-injection`
and `off-by-one` each add one seeded bug; open one PR per branch.
MD

cat > app/users.py <<'PY'
import sqlite3


def get_connection(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def get_user_by_email(conn: sqlite3.Connection, email: str) -> sqlite3.Row | None:
    email = email.strip().lower()
    cursor = conn.cursor()
    cursor.execute("SELECT id, name, email FROM users WHERE email = ?", (email,))
    return cursor.fetchone()


def count_users(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
PY

cat > app/pagination.py <<'PY'
from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def paginate(items: Sequence[T], page: int, per_page: int = 20) -> list[T]:
    """Return one page of items. Pages start at 1."""
    if page < 1 or per_page < 1:
        raise ValueError("page and per_page must be >= 1")
    start = (page - 1) * per_page
    end = start + per_page
    return list(items[start:end])


def page_count(total: int, per_page: int = 20) -> int:
    return (total + per_page - 1) // per_page
PY

git add -A
git commit -qm "Demo app with tests"

git switch -q -c sql-injection main
cp "$DEMO/app/users.py" app/users.py
git commit -qam "Build the user lookup query with an f-string"

git switch -q -c off-by-one main
cp "$DEMO/app/pagination.py" app/pagination.py
git commit -qam "Rewrite pagination as an explicit loop"

git switch -q main
echo "Created $DEST with branches: $(git branch --format='%(refname:short)' | tr '\n' ' ')"
