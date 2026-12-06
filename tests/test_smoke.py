"""Smoke test: proves the package installs and imports, and that pytest is wired up."""

import code_review_pipeline


def test_package_imports_and_has_version() -> None:
    assert code_review_pipeline.__version__ == "0.1.0"
