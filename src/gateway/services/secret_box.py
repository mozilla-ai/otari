"""The key lives outside the database so a stolen dump is useless; a SQLite key file beside the
database protects only a leaked database file.
"""

import contextlib
import functools
import json
import os
import re
import secrets
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet, InvalidToken, MultiFernet

from gateway.core.env import otari_env
from gateway.log_config import logger

SECRET_KEY_ENV = "SECRET_KEY"
_GENERATE_HINT = "Generate one with `otari gen-secret-key`."

# The key read from a SQLite deployment's key file, used while ``OTARI_SECRET_KEY`` is unset.
_local_keys: list[str] = []


class SecretBoxUnavailableError(RuntimeError):
    """Surfaced as a set OTARI_SECRET_KEY error; it must never contain key material."""


class SecretDecryptionError(ValueError):
    """The message never echoes the ciphertext, so a wrong or rotated-away key degrades one
    credential instead of leaking or crashing.
    """


def generate_secret_key() -> str:
    return Fernet.generate_key().decode()


def _load_keys() -> list[str]:
    raw = otari_env(SECRET_KEY_ENV)
    if not raw:
        return list(_local_keys)
    return [key for key in re.split(r"[\s,]+", raw.strip()) if key]


def secret_key_file_for(database_file: Path) -> Path:
    return database_file.with_name(f"{database_file.name}.secret-key")


def use_local_secret_key(key_file: Path, *, may_generate: bool) -> None:
    """may_generate is false when the database holds values sealed with a key, since a new key could
    not open them: a missing file then raises.
    """
    if otari_env(SECRET_KEY_ENV):
        return
    try:
        key = key_file.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        if not may_generate:
            raise SecretBoxUnavailableError(
                f"This database holds encrypted credentials, but OTARI_SECRET_KEY is not set and the key file "
                f"{key_file} is missing. Restore that file or set OTARI_SECRET_KEY to the key they were stored "
                "with. Otari will not generate a new key, because it could not decrypt them."
            ) from None
        try:
            key = _create_key_file(key_file)
        except OSError as exc:
            logger.warning(
                "Could not write a secret key file at %s (%s), so provider credentials cannot be stored "
                "until OTARI_SECRET_KEY is set.",
                key_file,
                type(exc).__name__,
            )
            return
        logger.debug("Generated a secret key for stored credentials at %s. Back it up with the database.", key_file)
    try:
        Fernet(key.encode())
    except (ValueError, TypeError):
        raise SecretBoxUnavailableError(
            f"The secret key file {key_file} does not hold a valid Fernet key. Restore it or set OTARI_SECRET_KEY."
        ) from None
    _local_keys[:] = [key]


def forget_local_secret_key() -> None:
    _local_keys.clear()


def _create_key_file(key_file: Path) -> str:
    """Written to a temporary file then linked into place, so the file appears complete or not at
    all and a losing racer adopts the winner's key.
    """
    temporary = key_file.with_name(f"{key_file.name}.{secrets.token_hex(8)}.tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(generate_secret_key() + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        with contextlib.suppress(FileExistsError):
            os.link(temporary, key_file)
    finally:
        temporary.unlink(missing_ok=True)
    return key_file.read_text(encoding="utf-8").strip()


def configured_secret_keys() -> list[str]:
    return _load_keys()


def shares_secret_key(value: str) -> bool:
    return value in _load_keys()


def secret_box_configured() -> bool:
    return bool(_load_keys())


def get_secret_box() -> MultiFernet:
    keys = _load_keys()
    if not keys:
        raise SecretBoxUnavailableError(
            f"OTARI_SECRET_KEY is not set or is empty; it is required to store provider credentials. {_GENERATE_HINT}"
        )
    return _box_for(tuple(keys))


# Keyed on the keys themselves, so a changed OTARI_SECRET_KEY builds a new box
# while a read that opens many rows builds one.
@functools.lru_cache(maxsize=1)
def _box_for(keys: tuple[str, ...]) -> MultiFernet:
    try:
        fernets = [Fernet(key.encode()) for key in keys]
    except (ValueError, TypeError):
        # Do not include the offending value: it is key material.
        raise SecretBoxUnavailableError(f"OTARI_SECRET_KEY is not a valid Fernet key. {_GENERATE_HINT}") from None
    return MultiFernet(fernets)


def validate_secret_key() -> None:
    """A set but invalid key would otherwise pass startup and fail only when a credential is stored
    or read; unset is allowed.
    """
    if not secret_box_configured():
        return
    get_secret_box()


def encrypt_secret(plaintext: str) -> str:
    return get_secret_box().encrypt(plaintext.encode()).decode()


def decrypt_secret(ciphertext: str) -> str:
    try:
        return get_secret_box().decrypt(ciphertext.encode()).decode()
    except InvalidToken:
        raise SecretDecryptionError(
            "A stored provider credential could not be decrypted with the configured OTARI_SECRET_KEY."
        ) from None


def reencrypted(ciphertext: str | None) -> str | None:
    """Here because every store holding a ciphertext must re-seal it after the primary key changes."""
    return None if ciphertext is None else encrypt_secret(decrypt_secret(ciphertext))


def encrypt_mapping(values: Mapping[str, Any] | None) -> str | None:
    if values is None:
        return None
    return encrypt_secret(json.dumps(dict(values), sort_keys=True))


def decrypt_mapping(ciphertext: str | None) -> dict[str, Any] | None:
    if ciphertext is None:
        return None
    values: dict[str, Any] = json.loads(decrypt_secret(ciphertext))
    return values


def readable_mapping(ciphertext: str | None) -> dict[str, Any] | None:
    """A listing names a row whose secret has moved instead of failing, so an undecryptable one
    reads as nothing stored.
    """
    try:
        return decrypt_mapping(ciphertext)
    except (SecretBoxUnavailableError, SecretDecryptionError):
        return None
