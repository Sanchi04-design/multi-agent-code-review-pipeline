import base64
import pickle

import pytest

from app.session import dump_session, load_session


def test_round_trip() -> None:
    assert load_session(dump_session({"user": "ann"})) == {"user": "ann"}


def test_garbage_is_rejected() -> None:
    with pytest.raises(ValueError):
        load_session("not base64 at all!")


def test_only_json_cookies_are_accepted() -> None:
    forged = base64.b64encode(pickle.dumps({"user": "admin"})).decode()
    with pytest.raises(ValueError):
        load_session(forged)
