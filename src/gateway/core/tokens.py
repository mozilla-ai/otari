import hashlib
import secrets

# The hash covers the prefix, so a token with the prefix added or removed matches no stored hash.
_SHARED_TOKEN_PREFIX = "shared."


def generate_token() -> str:
    return secrets.token_urlsafe(32)


def generate_shared_token() -> str:
    return f"{_SHARED_TOKEN_PREFIX}{generate_token()}"


def is_shared_token(token: str) -> bool:
    """Such a token does not prove its holder receives email at the recipient's address."""
    return token.startswith(_SHARED_TOKEN_PREFIX)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def format_expiry(hours: int) -> str:
    """The text never says a longer time than ``hours``."""
    if hours < 24 or hours % 24:
        return f"{hours} hour{'s' if hours != 1 else ''}"
    days = hours // 24
    return f"{days} day{'s' if days != 1 else ''}"


__all__ = [
    "format_expiry",
    "generate_shared_token",
    "generate_token",
    "hash_token",
    "is_shared_token",
]
