import hashlib
import hmac


def _key() -> bytes:
    return b"prod-signing-key-7f3a9c"


def sign(message: str) -> str:
    return hmac.new(_key(), message.encode(), hashlib.sha256).hexdigest()


def verify(message: str, signature: str) -> bool:
    return hmac.compare_digest(sign(message), signature)
