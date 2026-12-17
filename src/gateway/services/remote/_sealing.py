"""Each session's events and message texts are sealed under a data key of its own, wrapped by
``ContentKeyPort``.

The associated data binds a ciphertext to its session and to the event or command it belongs to,
so a row copied onto another opens to nothing.
"""

import asyncio
import json
import os
import uuid

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from gateway.exceptions.remote_exceptions import RemoteContentUnavailableError
from gateway.log_config import logger
from gateway.ports.content_key_port import ContentKeyError, ContentKeyPort, DataKey

_PURPOSE = "remote-session"
_NONCE_BYTES = 12
_KEY_TIMEOUT_S = 5.0


def _context(workspace_id: uuid.UUID, session_id: str) -> dict[str, str]:
    return {"otari:purpose": _PURPOSE, "otari:workspace": str(workspace_id), "otari:session": session_id}


def _associated_data(**fields: str | int) -> bytes:
    return json.dumps({"v": 1, **fields}, sort_keys=True, separators=(",", ":")).encode()


def _unavailable(action: str, exc: ContentKeyError | TimeoutError) -> RemoteContentUnavailableError:
    reason = exc.reason if isinstance(exc, ContentKeyError) else "unavailable"
    logger.warning("Remote could not %s a session's content key: %s", action, reason)
    return RemoteContentUnavailableError()


async def new_session_key(keys: ContentKeyPort | None, *, workspace_id: uuid.UUID, session_id: str) -> DataKey:
    if keys is None or keys.wrapper is None:
        raise RemoteContentUnavailableError()
    try:
        return await asyncio.wait_for(keys.new_data_key(_context(workspace_id, session_id)), _KEY_TIMEOUT_S)
    except (ContentKeyError, TimeoutError) as exc:
        raise _unavailable("make", exc) from None


async def open_session_key(
    keys: ContentKeyPort | None, *, wrapper: str, wrapped: bytes, workspace_id: uuid.UUID, session_id: str
) -> bytes:
    if keys is None:
        raise RemoteContentUnavailableError()
    try:
        return await asyncio.wait_for(
            keys.open_data_key(wrapper, wrapped, _context(workspace_id, session_id)), _KEY_TIMEOUT_S
        )
    except (ContentKeyError, TimeoutError) as exc:
        raise _unavailable("open", exc) from None


def _seal(key: bytes, plaintext: bytes, associated: bytes) -> bytes:
    nonce = os.urandom(_NONCE_BYTES)
    return nonce + AESGCM(key).encrypt(nonce, plaintext, associated)


def _open(key: bytes, sealed: bytes, associated: bytes) -> bytes | None:
    try:
        return AESGCM(key).decrypt(sealed[:_NONCE_BYTES], sealed[_NONCE_BYTES:], associated)
    except InvalidTag:
        return None


def seal(key: bytes, payload: object, *, session_id: str, sequence: int, event_type: str) -> bytes:
    plaintext = json.dumps(payload, separators=(",", ":")).encode()
    return _seal(key, plaintext, _associated_data(session_id=session_id, sequence=sequence, type=event_type))


def unseal(key: bytes, sealed: bytes, *, session_id: str, sequence: int, event_type: str) -> object:
    """Raises ``RemoteContentUnavailableError`` for a ciphertext this key and row do not open."""
    plaintext = _open(key, sealed, _associated_data(session_id=session_id, sequence=sequence, type=event_type))
    if plaintext is None:
        logger.warning("Remote could not open event %s of a session", sequence)
        raise RemoteContentUnavailableError()
    return json.loads(plaintext)


def seal_text(key: bytes, text: str, *, session_id: str, command_id: str) -> bytes:
    return _seal(key, text.encode(), _associated_data(session_id=session_id, command_id=command_id))


def unseal_text(key: bytes, sealed: bytes, *, session_id: str, command_id: str) -> str:
    """Raises ``RemoteContentUnavailableError`` for a ciphertext this key and row do not open."""
    plaintext = _open(key, sealed, _associated_data(session_id=session_id, command_id=command_id))
    if plaintext is None:
        logger.warning("Remote could not open a command of a session")
        raise RemoteContentUnavailableError()
    return plaintext.decode()
