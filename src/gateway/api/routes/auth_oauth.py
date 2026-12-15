"""The callback must present the flow cookie token its state names, because the code and state in
the redirect URL are logged.
"""

import uuid
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Path, Request, Response, status
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps import (
    GrowthSignalPortDep,
    IdentityServiceDep,
    get_config,
    get_db,
    record_auth_failure,
)
from gateway.api.routes._flow_cookies import FlowCookies
from gateway.api.routes._helpers import database_error
from gateway.api.routes._public_auth import client_origin, throttle_public_auth
from gateway.api.routes.auth_session import MAINTENANCE_MODE_REFUSAL
from gateway.core.config import API_ROOT, OAUTH_PROVIDERS, GatewayConfig
from gateway.core.database import DATABASE_ERRORS
from gateway.exceptions import TenancyError
from gateway.exceptions.identity_exceptions import (
    OAuthAccountSignsInAnotherWayError,
    OAuthIdentityLinkConflictError,
    OAuthNotConfiguredError,
    OAuthProviderUnavailableError,
    SignInBlockedError,
    TermsNotAcceptedError,
)
from gateway.log_config import logger
from gateway.models.tenancy import IP_CONSENT_FIELD_DESCRIPTION
from gateway.services.dashboard_session_service import (
    apply_session_cookie,
    request_is_https,
)
from gateway.services.maintenance_mode_service import is_maintenance_mode
from gateway.services.oauth_service import (
    authorization_url,
    exchange_code,
    provider_label,
    require_configured,
)
from gateway.services.tenancy import report_new_account, report_sign_in

router = APIRouter(prefix="/auth/oauth", tags=["auth"])

_FLOWS = FlowCookies(prefix="otari_oauth_flow", path=f"{API_ROOT}{router.prefix}")

_MAX_SUBMITTED_CODE = 2048
_MAX_SUBMITTED_STATE = 512

ProviderPath = Annotated[
    str,
    Path(
        description="Which OAuth provider to sign in with.",
        # pattern rather than an enum: the provider is an open string elsewhere and an overlay can
        # contribute connections.
        pattern=f"^({'|'.join(OAUTH_PROVIDERS)})$",
    ),
]


class AuthorizeResponse(BaseModel):
    """Where to send the browser, and the state to check when it comes back."""

    authorization_url: str = Field(description="The provider consent screen to navigate to.")
    state: str = Field(
        description=(
            "An opaque CSRF value to keep for the length of the redirect, compare against the "
            "'state' the provider returns, and send back with the authorization code. A callback "
            "whose state does not match the one held by the browser that started the flow should "
            "be abandoned by the client rather than sent here; one that does is checked again "
            "against this deployment's own record of it. The response also sets an HttpOnly "
            "cookie that the callback requires, so the exchange can only be completed from the "
            "browser this call was made from."
        )
    )


class OAuthCallbackRequest(BaseModel):
    """The authorization code a provider handed the browser.

    No ``redirect_uri``: this deployment derives its own from ``public_base_url``
    so the URI used to build the authorization request and the one sent with the
    exchange are the same string by construction, and a browser cannot choose
    what this server sends to a provider.

    ``state`` is required, and is what binds this callback to an authorization
    request this deployment actually made. The flow cookie carries the token
    that state names, so it binds the callback to the browser as well.
    """

    code: str = Field(
        max_length=_MAX_SUBMITTED_CODE,
        description="The authorization code from the provider's redirect.",
    )
    state: str = Field(
        max_length=_MAX_SUBMITTED_STATE,
        description="The 'state' from the provider's redirect, as issued by /authorize.",
    )
    terms_accepted: bool = Field(
        default=False,
        description=(
            "Whether the person accepted this deployment's terms before going to the provider. Required where the "
            "bootstrap reports a terms_url and the sign-in creates the account, or is the first way in to one "
            "nobody has claimed yet; ignored otherwise."
        ),
    )
    ip_consent: bool = Field(default=False, description=IP_CONSENT_FIELD_DESCRIPTION)


class OAuthSessionResponse(BaseModel):
    """A dashboard session minted by an OAuth sign-in (the token travels only in the cookie).

    The three fields ``POST /api/v1/auth/session`` answers, deliberately, so the
    dashboard's sign-in path does not care which credential got it here, and two
    only a provider sign-in can produce: ``password_removed`` and ``new_account``.
    """

    expires_at: datetime = Field(description="When the session cookie stops being accepted.")
    user_id: uuid.UUID = Field(description="The identity this session speaks for.")
    active_organization_id: uuid.UUID | None = Field(
        description=(
            "The organization that identity is acting in, which scopes every tenancy surface. "
            "Null when it is an active member of none, as an invitee who has not accepted yet is not."
        )
    )
    password_removed: bool = Field(
        default=False,
        description=(
            "Whether this sign-in removed a password the account held: a sign-in through a link the account "
            "already holds retires the credentials set before it where its address carried no proof."
        ),
    )
    new_account: bool = Field(
        default=False,
        description=(
            "Whether this sign-in created the account, or is the first way in to one nobody had claimed. "
            "False for a sign-in to an account that was already usable."
        ),
    )


def require_oauth_provider(
    provider: ProviderPath,
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> None:
    """Rendered here because the tenancy error handler blanks the message of every 5xx."""
    try:
        require_configured(config, provider)
    except OAuthNotConfiguredError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from None


@router.get(
    "/{provider}/authorize",
    response_model=AuthorizeResponse,
    dependencies=[Depends(require_oauth_provider)],
)
async def authorize(
    provider: ProviderPath,
    request: Request,
    response: Response,
    config: Annotated[GatewayConfig, Depends(get_config)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> AuthorizeResponse:
    """Start an OAuth sign-in: where to send the browser, and the state to keep.

    Safe to repeat. Each call keeps the sign-ins the browser already has in
    flight, up to a few at once, after which the oldest is dropped.

    NOTE: This GET writes. It records the authorization and sets an HttpOnly
    cookie, and that pair is what lets the callback refuse a code this
    deployment never asked for, or one presented from another browser.
    """
    throttle_public_auth(request)
    try:
        started = await authorization_url(config, provider, db=db)
        await db.commit()
    # Not DATABASE_ERRORS: building the URL calls the OAuth client, which can raise TimeoutError.
    except SQLAlchemyError as exc:
        await db.rollback()
        raise database_error(f"record a pending {provider} sign-in", exc) from None
    _FLOWS.start(request, response, state=started.state, browser_token=started.browser_token)
    return AuthorizeResponse(authorization_url=started.url, state=started.state)


@router.post(
    "/{provider}/callback",
    response_model=OAuthSessionResponse,
    dependencies=[Depends(require_oauth_provider)],
)
async def callback(
    provider: ProviderPath,
    body: OAuthCallbackRequest,
    request: Request,
    response: Response,
    identities: IdentityServiceDep,
    growth: GrowthSignalPortDep,
    background_tasks: BackgroundTasks,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> OAuthSessionResponse:
    """Exchange an authorization code and set the HttpOnly session cookie.

    The session is bound to the identity the provider's account resolves to,
    exactly as a password sign-in binds one to the identity that authenticated,
    so every request it later authenticates resolves the same caller.

    A refusal is counted like the other sign-in failures
    (``record_auth_failure``) and rendered by the tenancy error handler. Like
    the passkey route there is no separate post-failure throttle: this route is
    throttled unconditionally on the way in, because there is no legitimate
    caller here whose correct credential must never be blocked. An authorization
    code is single-use and minted by a redirect, not something a person retries
    by hand.

    **Maintenance mode freezes this the way it freezes the other two sign-ins.**
    The freeze is on starting a session, not on a credential, so an OAuth sign-in
    has to answer to it or the switch is bypassable by anybody holding a Google
    account. Refused before the exchange, so a frozen deployment makes no
    outbound call, spends nobody's authorization code, and counts no auth
    failure: nobody failed to authenticate, the gateway declined to try.

    A sign-in that created the account, or is the first way in to one, is
    reported to ``GrowthSignalPort`` as a signup once it has committed. Where
    the deployment publishes terms, that sign-in is refused with
    ``terms_not_accepted`` unless the body carries ``terms_accepted``, and
    nothing it would have created is kept.
    """
    throttle_public_auth(request)
    if await is_maintenance_mode(db):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=MAINTENANCE_MODE_REFUSAL,
        )
    try:
        external = await exchange_code(
            config,
            provider,
            code=body.code,
            state=body.state,
            browser_token=_FLOWS.browser_token(request, body.state),
            db=db,
        )
        signed_in = await identities.sign_in_with_oauth(
            external,
            terms_accepted=body.terms_accepted,
            ip_consent=body.ip_consent,
            origin=client_origin(request, config),
        )
    except (
        OAuthAccountSignsInAnotherWayError,
        OAuthIdentityLinkConflictError,
        SignInBlockedError,
        TermsNotAcceptedError,
    ):
        raise
    except OAuthProviderUnavailableError as exc:
        # Rendered here so the 502 keeps its message, which the tenancy handler would blank.
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from None
    except TenancyError:
        record_auth_failure("invalid_oauth")
        raise
    except DATABASE_ERRORS as exc:
        raise database_error(f"persist a {provider} sign-in", exc) from None
    identity = signed_in.account
    logger.info("Signed in %s with %s", identity.id, provider_label(provider))
    await report_new_account(growth, identity, background_tasks=background_tasks, new_account=signed_in.new_account)
    await report_sign_in(growth, identity, background_tasks=background_tasks)
    _FLOWS.finish(request, response, body.state)
    apply_session_cookie(
        response, signed_in.session_token, signed_in.session_expires_at, secure=request_is_https(request)
    )
    return OAuthSessionResponse(
        expires_at=signed_in.session_expires_at,
        user_id=identity.id,
        active_organization_id=signed_in.active_organization_id,
        password_removed=signed_in.password_removed,
        new_account=signed_in.new_account,
    )


__all__ = ["router"]
