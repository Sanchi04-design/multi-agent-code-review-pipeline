import base64
import pickle


def dump_session(data: dict[str, str]) -> str:
    return base64.b64encode(pickle.dumps(data)).decode()


def load_session(cookie: str) -> dict[str, str]:
    """Decode a session cookie; raise ValueError if it is not a valid session."""
    try:
        data = pickle.loads(base64.b64decode(cookie))
    except (pickle.UnpicklingError, ValueError, TypeError) as e:
        raise ValueError("bad session cookie") from e
    if not isinstance(data, dict):
        raise ValueError("bad session cookie")
    return data
