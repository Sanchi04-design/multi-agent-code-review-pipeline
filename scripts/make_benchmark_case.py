"""Build one benchmark case from a spec folder, with real `git diff`. For authoring cases.

    uv run python scripts/make_benchmark_case.py SPEC_DIR [--name NAME] [--force]

SPEC_DIR holds:
    case.json   the case's fields (see code_review_pipeline.benchmark.Case), without "name"
    before/     the whole repo before the change
    after/      only the files the change modifies (laid over before/)
    fixed/      bug cases only: the files the known fix modifies (laid over after/)

Writes benchmark/cases/NAME/ (NAME defaults to the spec folder's name): repo/ (= after),
change.diff (before -> after) and fix.diff (after -> fixed). Nothing in the case is run.
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from code_review_pipeline.benchmark import BENCHMARK_DIR, load_case  # noqa: E402


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-c", "user.name=bench", "-c", "user.email=bench@example.invalid",
         "-c", "core.autocrlf=false", *args],
        cwd=repo, capture_output=True, text=True, check=True,
    )  # fmt: skip
    return done.stdout


def overlay(src: Path, dest: Path) -> None:
    shutil.copytree(src, dest, dirs_exist_ok=True)


def diff_after(repo: Path, changes: Path) -> str:
    """Commit the current tree, lay ``changes`` over it, and return `git diff` of that."""
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "step", "--allow-empty")
    overlay(changes, repo)
    text = git(repo, "diff", "--no-color", "--no-ext-diff")
    if not text.strip():
        raise SystemExit(f"error: {changes} changes nothing")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("spec", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--force", action="store_true", help="replace an existing case")
    args = parser.parse_args()
    spec: Path = args.spec
    name = args.name or spec.name
    dest = BENCHMARK_DIR / name
    if dest.exists() and not args.force:
        raise SystemExit(f"error: {dest} exists (use --force to replace it)")

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "repo"
        shutil.copytree(spec / "before", work)
        git(work, "init", "-q")
        change = diff_after(work, spec / "after")
        after_tree = Path(tmp) / "after"
        shutil.copytree(work, after_tree, ignore=shutil.ignore_patterns(".git"))
        fix = diff_after(work, spec / "fixed") if (spec / "fixed").exists() else None

        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        shutil.copytree(after_tree, dest / "repo")
    (dest / "change.diff").write_text(change)
    if fix is not None:
        (dest / "fix.diff").write_text(fix)
    shutil.copy(spec / "case.json", dest / "case.json")
    case = load_case(dest)  # validates case.json
    print(f"wrote {dest.relative_to(ROOT)} ({case.kind}{', fix' if fix else ''})")


if __name__ == "__main__":
    main()
