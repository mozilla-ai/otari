"""Once the bootstrap operator has a password the master key is refused for sign-in, and only that
operator's password decides this.
"""

import uuid
from datetime import datetime
from typing import Annotated, Self

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, Field, model_validator
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps import (
    GrowthSignalPortDep,
    IdentityServiceDep,
    MembershipListenerDep,
    UnitOfWorkDep,
    get_config,
    get_db,
    is_valid_master_key,
    record_auth_failure,
)
from gateway.api.routes._helpers import database_error
from gateway.core.addresses import MAX_STORED_ADDRESS_LENGTH
from gateway.core.config import GatewayConfig
from gateway.core.database import DATABASE_ERRORS
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.identity_exceptions import EmailNotVerifiedError, InvalidCredentialsError
from gateway.log_config import logger
from gateway.models.tenancy import User as TenancyUser
from gateway.rate_limit import RateLimiter
from gateway.services.dashboard_session_service import (
    SESSION_COOKIE_NAME,
    apply_session_cookie,
    clear_session_cookie,
    request_is_https,
    revoke_dashboard_session,
)
from gateway.services.maintenance_mode_service import is_maintenance_mode
from gateway.services.organizations import MembershipListener
from gateway.services.password_service import MAX_PASSWORD_BYTES
from gateway.services.tenancy.provisioning_service import ensure_bootstrap_identity
from gateway.services.tenancy.user_service import authenticate, operator_has_password, report_sign_in

router = APIRouter(prefix="/auth/session", tags=["auth"])

MASTER_KEY_SIGN_IN_RETIRED = (
    "Master-key sign-in is retired on this deployment: it has been claimed with a password. "
    "Sign in with your email and password. The master key still authenticates the management API."
)

MAINTENANCE_MODE_REFUSAL = (
    "This gateway is in maintenance mode and is not starting new dashboard sessions right now. "
    "Try again shortly. The management API is unaffected and still accepts the master key."
)


class CreateSessionRequest(BaseModel):
    """Sign in to the dashboard with exactly one credential.

    A flat body with an optional field per credential, rather than a tagged
    union: it is one extra key on the wire, it generates a client type a
    hand-written form can fill in, and the validator below makes the two forms
    exclusive anyway.

    The example carries one credential, because a generated example is a body
    somebody will post: the schema alone would produce every field at once,
    which is the one shape the validator below refuses.
    """

    model_config = {"json_schema_extra": {"example": {"email": "operator@example.com", "password": "a-real-password"}}}

    # ASGI buffers the whole body before validation, so these bounds only cap credential cost;
    # capping the body belongs to the proxy.
    master_key: str | None = Field(
        default=None,
        max_length=512,
        description=(
            "The gateway master key; verified once and never stored by the browser. Accepted only "
            "while the operator identity has no password, which is to say while nobody has claimed "
            "this deployment (see GET /api/v1/bootstrap)."
        ),
    )
    email: str | None = Field(
        default=None,
        max_length=MAX_STORED_ADDRESS_LENGTH,
        description="The identity's sign-in address.",
    )
    password: str | None = Field(
        default=None,
        # Anything longer than MAX_PASSWORD_BYTES cannot match a hash this gateway wrote.
        max_length=MAX_PASSWORD_BYTES,
        description="The identity's password.",
    )

    @model_validator(mode="after")
    def _exactly_one_credential(self) -> Self:
        by_master_key = self.master_key is not None
        by_password = self.email is not None or self.password is not None
        if by_master_key and by_password:
            msg = "Send either master_key or email and password, not both"
            raise ValueError(msg)
        if by_password and not (self.email and self.password):
            msg = "Both email and password are required to sign in with a password"
            raise ValueError(msg)
        if not by_master_key and not by_password:
            msg = "Send either master_key or email and password"
            raise ValueError(msg)
        return self


class SessionResponse(BaseModel):
    """A freshly minted dashboard session (the token travels only in the cookie)."""

    expires_at: datetime = Field(description="When the session cookie stops being accepted.")
    user_id: uuid.UUID = Field(description="The identity this session speaks for.")
    active_organization_id: uuid.UUID | None = Field(
        description=(
            "The organization that identity is acting in, which scopes every tenancy surface. "
            "Null when it is an active member of none, as an invitee who has not accepted yet is not."
        )
    )


def _check_login_rate_limit(request: Request) -> None:
    """Client IP comes from request.client.host, which uvicorn rewrites only for trusted peers;
    parsing X-Forwarded-For would bypass the throttle.
    """
    login_rate_limiter: RateLimiter | None = getattr(request.app.state, "login_rate_limiter", None)
    if login_rate_limiter is None:
        return
    client_ip = request.client.host if request.client else None
    if client_ip is None:
        return
    try:
        login_rate_limiter.check(client_ip)
    except HTTPException:
        logger.warning("Dashboard sign-in rate limit exceeded for %s", client_ip)
        raise


async def _sign_in_with_master_key(
    master_key: str,
    request: Request,
    db: AsyncSession,
    config: GatewayConfig,
    *,
    uow: UnitOfWork,
    membership_listener: MembershipListener,
) -> TenancyUser:
    """The refusal is a 403 after verification: the key is valid but this use is over, so stale
    clients show the right message.
    """
    if not await is_valid_master_key(master_key, config, db):
        record_auth_failure("invalid_key")
        _check_login_rate_limit(request)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid master key")
    if await operator_has_password(db):
        record_auth_failure("master_key_sign_in_retired")
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=MASTER_KEY_SIGN_IN_RETIRED)
    # It commits its own work, so it runs before the session row is staged.
    return await ensure_bootstrap_identity(
        db,
        uow=uow,
        membership_listener=membership_listener,
    )


async def _sign_in_with_password(email: str, password: str, request: Request, db: AsyncSession) -> TenancyUser:
    """EmailNotVerifiedError is converted here so a failed sign-in is counted and throttled; the
    tenancy handler does neither.
    """
    try:
        return await authenticate(db, email=email, password=password)
    except InvalidCredentialsError as exc:
        record_auth_failure("invalid_password")
        _check_login_rate_limit(request)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=exc.message) from None
    except EmailNotVerifiedError as exc:
        record_auth_failure("email_not_verified")
        _check_login_rate_limit(request)
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=exc.message) from None


@router.post("")
async def create_session(
    body: CreateSessionRequest,
    request: Request,
    response: Response,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    uow: UnitOfWorkDep,
    membership_listener: MembershipListenerDep,
    identities: IdentityServiceDep,
    growth: GrowthSignalPortDep,
    background_tasks: BackgroundTasks,
) -> SessionResponse:
    """Verify a sign-in credential and set the HttpOnly session cookie.

    The session is bound to the identity that authenticated, so every request it
    later authenticates resolves a user and that user's active organization
    rather than only "a credential was presented once". The response names both,
    so a client knows who it is signed in as without a second call.

    The rate-limit check deliberately runs only after a failed verification,
    not before it: a pre-verification gate can't know whether *this* attempt
    would have succeeded, so once an IP has used up its failure quota it
    would end up blocking that IP's legitimate owner too, not just further
    attackers. Running after verification also means the throttle bounds how
    many verdicts an IP gets, not how much work it can cause: a password attempt
    pays for a bcrypt verification (cost 12, on the order of 200ms of CPU, and
    one is burned against a stand-in hash even for an address nobody holds)
    before the limit is consulted, so a 429 costs the same as a 401. A gateway
    exposed to the internet should rate-limit this path at the proxy as well.

    The maintenance-mode check runs before either credential is verified, and
    refuses both. Before, because a frozen deployment should not spend a bcrypt
    verification per attempt and the refusal is not about the credential
    anyway; both, because the way back out is the master key against
    ``PATCH /api/v1/settings/maintenance-mode`` through the header, which never
    passes through this door. That is what keeps the way back out off the frozen
    path, and it is why no identity needs an exemption here; an operator who no
    longer holds the master key recovers by setting ``OTARI_MASTER_KEY`` and
    restarting, which is a restart rather than a click. It leaks nothing
    either: ``GET /api/v1/bootstrap`` already publishes the same flag
    unauthenticated, so the sign-in screen can render the right page.
    """
    if await is_maintenance_mode(db):
        # Not counted in AUTH_FAILURES: nobody failed to authenticate, and counting would alert
        # operators during their own redeploy.
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=MAINTENANCE_MODE_REFUSAL,
        )
    if body.master_key is not None:
        identity = await _sign_in_with_master_key(
            body.master_key,
            request,
            db,
            config,
            uow=uow,
            membership_listener=membership_listener,
        )
    else:
        assert body.email is not None and body.password is not None
        identity = await _sign_in_with_password(body.email, body.password, request, db)
    try:
        signed_in = await identities.sign_in(identity, asserted_email=None)
    except DATABASE_ERRORS as exc:
        raise database_error("persist a dashboard session on sign-in", exc) from None
    if body.master_key is None:
        await report_sign_in(growth, identity, background_tasks=background_tasks)
    apply_session_cookie(
        response, signed_in.session_token, signed_in.session_expires_at, secure=request_is_https(request)
    )
    return SessionResponse(
        expires_at=signed_in.session_expires_at,
        user_id=identity.id,
        active_organization_id=signed_in.active_organization_id,
    )


@router.delete("", status_code=status.HTTP_204_NO_CONTENT)
async def delete_session(
    request: Request,
    response: Response,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> None:
    """Sign out: revoke the cookie's session server-side and expire the cookie.

    Deliberately unauthenticated and idempotent: it only ever revokes the
    session named by the caller's own cookie, and the dashboard calls it on the
    401-bounce path where no valid credential exists anymore. Unlike the read
    path in ``deps.py`` it applies no Sec-Fetch-Site check: ``SameSite=Strict``
    already keeps cross-site requests from carrying the cookie, and the worst a
    forged call could do is sign the operator out.
    """
    token = request.cookies.get(SESSION_COOKIE_NAME)
    if token:
        try:
            await revoke_dashboard_session(db, token)
            await db.commit()
        except SQLAlchemyError:
            await db.rollback()
            # Raising would skip the cookie clear, since FastAPI discards the injected response on
            # an exception.
            logger.warning("Failed to revoke the dashboard session on sign-out", exc_info=True)
    clear_session_cookie(response, secure=request_is_https(request))
