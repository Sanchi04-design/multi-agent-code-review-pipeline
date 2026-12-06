import pytest

from app.signing import sign, verify


def test_verify(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SIGNING_KEY", "k1")
    assert verify("hello", sign("hello"))
    assert not verify("hello", sign("other"))


def test_key_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SIGNING_KEY", "k1")
    first = sign("hello")
    monkeypatch.setenv("SIGNING_KEY", "k2")
    assert sign("hello") != first
