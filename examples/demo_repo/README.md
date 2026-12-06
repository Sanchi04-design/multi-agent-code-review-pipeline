# Demo repo (Phase 3 exit check)

A tiny project with the two seeded bugs from `examples/sql_injection.diff` and
`examples/off_by_one.diff` already in it: the files here are the "after" side of those diffs,
line for line. Its tests fail on the bugs.

This is code under review: its tests run only inside the Docker sandbox, never on the host.
The main project's pytest only collects `tests/` (see `testpaths` in `pyproject.toml`).
