"""The generated key is stored only as a SHA-256 hash and shown once in a setup link; an operator-
provided key always wins.
"""

import hashlib
import secrets
from typing import Any, cast

from sqlalchemy import update
from sqlalchemy.engine import CursorResult
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.config import GatewayConfig
from gateway.log_config import logger
from gateway.models.platform import RuntimeSetting

# Stored in runtime_settings; ignored by runtime_settings_service (not a SETTABLE_KEY).
MASTER_KEY_HASH_KEY = "master_key_hash"
_MASTER_KEY_PREFIX = "otari-mk-"


class MasterKeyRotationConflictError(RuntimeError): ...


def generate_master_key() -> str:
    return f"{_MASTER_KEY_PREFIX}{secrets.token_urlsafe(32)}"


def is_generated_master_key(token: str) -> bool:
    return token.startswith(_MASTER_KEY_PREFIX)


def hash_master_key(token: str) -> str:
    """Deliberately not ``auth.hash_key``: a master key has its own shape and storage, so the two
    hashes stay independent.
    """
    return hashlib.sha256(token.encode()).hexdigest()


async def load_master_key_hash(session: AsyncSession) -> str | None:
    row = await session.get(RuntimeSetting, MASTER_KEY_HASH_KEY)
    return row.value if row else None


async def adopt_stored_master_key(config: GatewayConfig, session: AsyncSession) -> None:
    """For a process that must not generate one: a key an API instance generated still opens ``/metrics``."""
    if not config.master_key:
        config._master_key_hash = await load_master_key_hash(session)


async def ensure_master_key(config: GatewayConfig, session: AsyncSession) -> str | None:
    """A persistence failure is logged, not raised: inference still serves, and only the management
    API stays locked until a key is available.
    """
    if config.master_key:
        return None
    try:
        existing = await load_master_key_hash(session)
        if existing:
            config._master_key_hash = existing
            return None
        token = generate_master_key()
        hashed = hash_master_key(token)
        session.add(RuntimeSetting(key=MASTER_KEY_HASH_KEY, value=hashed))
        await session.commit()
        config._master_key_hash = hashed
        return token
    except SQLAlchemyError:
        await session.rollback()
        # With several replicas on a shared DB, all race the first INSERT; losers adopt the winner's
        # hash instead of leaving the management API locked at 503.
        existing = await load_master_key_hash(session)
        if existing:
            config._master_key_hash = existing
            return None
        logger.warning("Could not persist a generated master key; the management API stays locked until one is set.")
        return None


async def stage_generated_master_key_rotation(session: AsyncSession, current_hash: str) -> tuple[str, str]:
    """Commit before updating the in-memory hash so a failed write never invalidates the current key
    in this worker.
    """
    token = generate_master_key()
    hashed = hash_master_key(token)
    result = cast(
        CursorResult[Any],
        await session.execute(
            update(RuntimeSetting)
            .where(RuntimeSetting.key == MASTER_KEY_HASH_KEY, RuntimeSetting.value == current_hash)
            .values(value=hashed)
        ),
    )
    if result.rowcount != 1:
        raise MasterKeyRotationConflictError("The master key was already rotated. Reload and try again.")
    return token, hashed


def interface_url(config: GatewayConfig) -> str:
    if config.effective_ui_base_url:
        return config.ui_link("")
    host = "localhost" if config.host in ("0.0.0.0", "::", "") else config.host
    if ":" in host:
        host = f"[{host}]"
    return f"http://{host}:{config.port}"


def setup_link(config: GatewayConfig, token: str) -> str:
    """The key rides in the URL fragment, which a browser keeps to itself: it reaches no server,
    access log or ``Referer`` header.
    """
    path = f"/setup#key={token}"
    if config.effective_ui_base_url:
        return config.ui_link(path)
    return f"{interface_url(config)}{path}"


def startup_notice(config: GatewayConfig, version: str, generated_key: str | None) -> list[str]:
    """The setup link is on a line of its own so it copies cleanly, and is the only place a
    generated key is ever shown.
    """
    running = f"Otari {version} is running at {interface_url(config)}"
    if generated_key is None:
        return [running, f"Sign in at {interface_url(config)}/"]
    return [
        "",
        running,
        "",
        "Open this link to choose your password and finish setup:",
        "",
        setup_link(config, generated_key),
        "",
        "It is shown only once and carries your master key, so treat it like one.",
        "",
    ]
