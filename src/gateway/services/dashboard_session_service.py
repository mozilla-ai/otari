"""An opaque token rather than the platform JWT: sessions are revocable server-side, and live in the
database so every replica accepts them.
"""

import hashlib
import uuid
from datetime import UTC, datetime
from typing import Any, cast

from fastapi import Request, Response
from sqlalchemy import delete, select, update
from sqlalchemy.engine import CursorResult
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col

from gateway.core.config import GatewayConfig
from gateway.core.database import create_session, describe_database_error
from gateway.log_config import logger
from gateway.models.platform import RuntimeSetting
from gateway.models.tenancy import DashboardSession, User
from gateway.repositories.identity import PersonalAccessTokenRepository
from gateway.services.master_key_service import hash_master_key

SESSION_COOKIE_NAME = "otari_dashboard_session"
# Hash of the master key the existing sessions were minted under, so a key change across a restart
# revokes them; not a SETTABLE_KEY.
SESSION_KEY_MARKER = "dashboard_session_master_key_hash"


def hash_session_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _as_utc(value: datetime) -> datetime:
    """Treat a naive stored datetime as the UTC it was written as (SQLite)."""
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


async def resolve_dashboard_session(db: AsyncSession, token: str) -> User | None:
    """Join the identity in one query, since a lazy ``relationship()`` raises ``MissingGreenlet`` on
    an ``AsyncSession``.
    """
    row = (
        await db.execute(
            select(DashboardSession, User)
            .join(User, col(User.id) == DashboardSession.user_id)
            .where(DashboardSession.token_hash == hash_session_token(token))
        )
    ).first()
    if row is None:
        return None
    # Annotated rather than tuple-unpacked: a two-entity ``Row`` types as ``Any`` under mypy strict.
    session: DashboardSession = row[0]
    identity: User = row[1]
    if _as_utc(session.expires_at) < datetime.now(UTC):
        return None
    if not identity.is_active:
        await _revoke_deactivated_identity_sessions(identity.id)
        return None
    return identity


async def _revoke_deactivated_identity_sessions(user_id: uuid.UUID) -> None:
    """Refusing without deleting would hand a re-activated identity back every cookie it held; runs
    on its own session so it commits nothing else.
    """
    try:
        async with create_session() as session:
            await revoke_user_dashboard_sessions(session, user_id)
            await session.commit()
    except SQLAlchemyError as exc:
        logger.warning(
            "Could not revoke the sessions of deactivated identity %s: %s", user_id, describe_database_error(exc)
        )


async def revoke_dashboard_session(db: AsyncSession, token: str) -> None:
    await db.execute(delete(DashboardSession).where(DashboardSession.token_hash == hash_session_token(token)))


async def revoke_all_dashboard_sessions(db: AsyncSession) -> None:
    """An access token is minted from a session, so it goes with them."""
    await db.execute(delete(DashboardSession))
    await PersonalAccessTokenRepository(db).delete_all()


async def revoke_user_dashboard_sessions(
    db: AsyncSession, user_id: uuid.UUID, *, keep_token_hash: str | None = None
) -> None:
    """``keep_token_hash`` spares the caller's own session; a caller with no session of their own
    passes nothing and every session for that identity ends.
    """
    statement = delete(DashboardSession).where(DashboardSession.user_id == user_id)
    if keep_token_hash is not None:
        statement = statement.where(DashboardSession.token_hash != keep_token_hash)
    await db.execute(statement)
    await PersonalAccessTokenRepository(db).delete_all_for_users({user_id})


async def record_session_key_marker(db: AsyncSession, key_hash: str) -> None:
    result = cast(
        CursorResult[Any],
        await db.execute(update(RuntimeSetting).where(RuntimeSetting.key == SESSION_KEY_MARKER).values(value=key_hash)),
    )
    if result.rowcount == 0:
        db.add(RuntimeSetting(key=SESSION_KEY_MARKER, value=key_hash))


async def revoke_sessions_on_master_key_change(config: GatewayConfig, db: AsyncSession) -> None:
    """A configured key rotates by restart, which no request handler observes, so comparing a stored
    hash at startup revokes the old sessions.
    """
    current = hash_master_key(config.master_key) if config.master_key is not None else config._master_key_hash
    if current is None:
        return
    try:
        row = await db.get(RuntimeSetting, SESSION_KEY_MARKER)
        if row is not None and row.value == current:
            return
        if row is not None:
            await revoke_all_dashboard_sessions(db)
        await record_session_key_marker(db, current)
        await db.commit()
    except SQLAlchemyError:
        await db.rollback()
        logger.warning("Could not check dashboard sessions against the current master key; skipping for this boot.")


def request_is_https(request: Request) -> bool:
    """uvicorn honors ``X-Forwarded-Proto`` only from trusted IPs, so honor it here: it only sets
    ``Secure``, and spoofing it only hurts the spoofer.
    """
    if request.url.scheme == "https":
        return True
    forwarded = request.headers.get("X-Forwarded-Proto", "")
    return forwarded.split(",")[0].strip().lower() == "https"


def apply_session_cookie(response: Response, token: str, expires_at: datetime, *, secure: bool) -> None:
    """``SameSite=Strict`` is the primary CSRF control; ``Path=/`` is as narrow as possible since
    management routes sit beside inference under ``/v1``.
    """
    max_age = max(0, int((expires_at - datetime.now(UTC)).total_seconds()))
    response.set_cookie(
        SESSION_COOKIE_NAME,
        token,
        max_age=max_age,
        httponly=True,
        secure=secure,
        samesite="strict",
        path="/",
    )


def clear_session_cookie(response: Response, *, secure: bool) -> None:
    response.delete_cookie(SESSION_COOKIE_NAME, path="/", secure=secure, httponly=True, samesite="strict")
