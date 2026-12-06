"""Opt-in test that makes ONE real call to Gemini. Excluded from normal runs.

Run with: uv run pytest -m live
It checks that the key loads from .env, the dev model name is valid, and Gemini accepts our
real ReviewerOutput schema (including "additionalProperties": false from extra="forbid").
"""

import os

import pytest
from dotenv import load_dotenv

from code_review_pipeline.gateway import complete_structured
from code_review_pipeline.models import ReviewerOutput

load_dotenv()

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.environ.get("GEMINI_API_KEY"), reason="GEMINI_API_KEY not set"),
]

SYSTEM = "You are a code reviewer. Report security and logic issues in the diff."
USER = """\
### app/db.py (modified)
@@ -1,2 +1,2 @@
    1   def get_user(conn, name):
    2 +     return conn.execute(f"SELECT * FROM users WHERE name = '{name}'").fetchone()
"""


def test_real_gemini_call_returns_valid_reviewer_output() -> None:
    out = complete_structured(SYSTEM, USER, ReviewerOutput)
    # Only the plumbing is checked here; whether the review is *good* is step 5's job.
    assert isinstance(out, ReviewerOutput)
    print(out.model_dump_json(indent=2))
