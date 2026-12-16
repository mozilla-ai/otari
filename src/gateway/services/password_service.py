"""Same bcrypt format as the platform, so identities sign in in both editions; the _async wrappers
keep ~200ms hashes off the event loop.
"""

import asyncio
import hashlib

import bcrypt

from gateway.core.lock_tracking import LockHeldError, is_lock_held

# The cost passlib defaults to, so a hash written here is indistinguishable from the platform's.
_BCRYPT_ROUNDS = 12

# bcrypt 5.0+ refuses passwords over 72 bytes (4.x truncated silently), so the caller enforces this
# ceiling with an actionable message.
MAX_PASSWORD_BYTES = 72

MIN_PASSWORD_LENGTH = 8

_absent_password_hash: str | None = None


def hash_password(password: str) -> str:
    """The caller checks the length ceiling; a password over MAX_PASSWORD_BYTES raises ValueError
    from bcrypt.
    """
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt(rounds=_BCRYPT_ROUNDS)).decode()


def verify_password(password: str, hashed_password: str) -> bool:
    """Returns False for anything bcrypt cannot parse, so a failed sign-in never becomes a 500."""
    try:
        return bcrypt.checkpw(password.encode(), hashed_password.encode())
    except ValueError:
        return False


def verify_absent_password(password: str) -> bool:
    """Burns a verification so a missing identity and a wrong password take equal time, closing a
    timing oracle on which addresses hold accounts.
    """
    global _absent_password_hash  # noqa: PLW0603
    if _absent_password_hash is None:
        _absent_password_hash = hash_password(hashlib.sha256(b"otari:no-such-identity").hexdigest())
    return verify_password(password, _absent_password_hash)


def _refuse_under_a_lock() -> None:
    """Raise where this task's transaction already holds a database lock.

    Raises:
        LockHeldError: a lock is held, so the derivation would hold it for its own duration.
    """
    if is_lock_held():
        msg = "a key derivation was asked for while this transaction held a database lock"
        raise LockHeldError(msg)


async def hash_password_async(password: str) -> str:
    _refuse_under_a_lock()
    return await asyncio.to_thread(hash_password, password)


async def verify_password_async(password: str, hashed_password: str) -> bool:
    _refuse_under_a_lock()
    return await asyncio.to_thread(verify_password, password, hashed_password)


async def verify_absent_password_async(password: str) -> bool:
    _refuse_under_a_lock()
    return await asyncio.to_thread(verify_absent_password, password)


__all__ = [
    "MAX_PASSWORD_BYTES",
    "MIN_PASSWORD_LENGTH",
    "hash_password",
    "hash_password_async",
    "verify_absent_password",
    "verify_absent_password_async",
    "verify_password",
    "verify_password_async",
]
