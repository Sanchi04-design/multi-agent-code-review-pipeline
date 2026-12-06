"""Tests for the critic. complete_structured is replaced by a fake: no LLM calls."""

import json
import logging
from typing import Any

import pytest

from code_review_pipeline import critic
from code_review_pipeline.critic import CRITIC_PROMPT, critique
from code_review_pipeline.models import CriticOutput, CriticVerdict, Finding

DIFF = """\
diff --git a/app/db.py b/app/db.py
--- a/app/db.py
+++ b/app/db.py
@@ -1,2 +1,2 @@
 def get_user(conn, name):
-    return conn.execute("SELECT * FROM users WHERE name = ?", (name,)).fetchone()
+    return conn.execute(f"SELECT * FROM users WHERE name = '{name}'").fetchone()
"""


def finding(line: int = 2, category: str = "security") -> Finding:
    return Finding(
        file="app/db.py",
        line_start=line,
        line_end=line,
        category=category,
        severity="high",
        confidence=0.95,  # the reviewer's own estimate; the critic must overwrite it
        explanation="SQL injection via f-string.",
    )


def verdict(f: Finding, confidence: float) -> CriticVerdict:
    return CriticVerdict(finding_id=f.id, confidence=confidence, reason="Checked.")


@pytest.fixture
def fake_llm(monkeypatch: pytest.MonkeyPatch):
    """Replace the gateway call; returns the given verdicts and records each call."""

    def install(*verdicts: CriticVerdict) -> list[dict[str, Any]]:
        calls: list[dict[str, Any]] = []

        def fake(
            system: str, user: str, response_model: type, model: str | None = None, name: str = ""
        ) -> Any:
            calls.append({"system": system, "user": user, "schema": response_model, "model": model})
            return CriticOutput(verdicts=list(verdicts))

        monkeypatch.setattr(critic, "complete_structured", fake)
        return calls

    return install


def test_no_findings_skips_llm(fake_llm) -> None:
    calls = fake_llm()
    assert critique(DIFF, []) == []
    assert calls == []


def test_confidence_is_overwritten_by_critic(fake_llm) -> None:
    f = finding()
    fake_llm(verdict(f, 0.7))
    [accepted] = critique(DIFF, [f])
    assert accepted.confidence == 0.7
    assert accepted.id == f.id


def test_threshold_keeps_equal_and_drops_below(fake_llm) -> None:
    at, below = finding(1), finding(2)
    fake_llm(verdict(at, 0.6), verdict(below, 0.59))
    assert [f.id for f in critique(DIFF, [at, below])] == [at.id]


def test_custom_min_confidence(fake_llm) -> None:
    f = finding()
    fake_llm(verdict(f, 0.7))
    assert critique(DIFF, [f], min_confidence=0.8) == []


def test_finding_without_verdict_is_dropped(fake_llm, caplog: pytest.LogCaptureFixture) -> None:
    judged, ignored = finding(1), finding(2)
    fake_llm(verdict(judged, 0.9))
    with caplog.at_level(logging.WARNING):
        result = critique(DIFF, [judged, ignored])
    assert [f.id for f in result] == [judged.id]
    assert "no verdict" in caplog.text


def test_unknown_verdict_ids_are_ignored(fake_llm) -> None:
    f = finding()
    fake_llm(CriticVerdict(finding_id="made-up", confidence=1.0, reason="?"), verdict(f, 0.8))
    assert [x.id for x in critique(DIFF, [f])] == [f.id]


def test_prompt_wiring(fake_llm) -> None:
    f = finding()
    calls = fake_llm(verdict(f, 0.9))
    critique(DIFF, [f], model="gemini/some-model")
    call = calls[0]
    assert call["system"] == CRITIC_PROMPT
    assert call["schema"] is CriticOutput
    assert call["model"] == "gemini/some-model"

    user = call["user"]
    assert '    2 +     return conn.execute(f"SELECT' in user[user.index("<diff>") :]
    sent = json.loads(user[user.index("<findings>") + 10 : user.index("</findings>")])
    assert sent[0]["id"] == f.id
    assert "confidence" not in sent[0]  # don't anchor the critic on the reviewer's guess
