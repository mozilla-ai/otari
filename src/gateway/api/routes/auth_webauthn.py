"""Passkey ceremonies and the credentials a person manages.

Two ceremonies, each two calls, plus a small CRUD surface over what they
produce. The split from ``auth_session.py`` is the one that file's docstring
already anticipated: a passkey needs a server-issued challenge before the
browser can answer, so it cannot be another field on the sign-in body. What it
shares with that endpoint is the end, not the beginning: a passkey sign-in mints
the same HttpOnly session cookie a password does, through the same
`gateway.services.dashboard_session_service`, so everything downstream of a
sign-in is unchanged.

**Which half is public.** ``/authenticate/options`` and ``/authenticate`` are
unauthenticated by necessity: they are how somebody who is not signed in signs
in. Both are throttled per client IP through ``throttle_public_auth``, like the
signup and reset routes. Everything else here (registering a passkey, listing,
renaming and deleting them) is behind the ordinary management credential, so a
passkey is always added by somebody who is already inside.

**Changing how an account signs in needs a recent proof.** Starting a
registration and removing a passkey both ask that the caller's session was
started, or re-proved, in the last few minutes (``AccountSecurityService``), so a
session left open on a shared machine cannot plant a passkey its holder keeps
after the session is gone. The two ``/reauthenticate`` routes are how a signed-in
caller re-proves one with a passkey; ``POST /auth/password/reauthenticate`` does
it with the password.

**Why registration is not a signup.** There is no way to arrive here without an
identity: registration attaches a credential to the caller's own session
identity. A deployment is still claimed with the master key and a password, and
a passkey joins an identity rather than creating one. See
`gateway.services.tenancy.webauthn_service`.

The options a ceremony issues, and the answer a browser sends back, are carried
as free-form objects rather than modeled field by field; see ``CeremonyOptions``
for why.
"""

import uuid
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps import (
    AccountSecurityServiceDep,
    CallerSessionHash,
    CurrentIdentity,
    GrowthSignalPortDep,
    IdentityServiceDep,
    get_config,
    get_db,
    record_auth_failure,
)
from gateway.api.routes._helpers import caller_ip, database_error
from gateway.api.routes._public_auth import throttle_public_auth

# The refusal is the same refusal, so it is imported rather than restated: the
# freeze is one deployment-wide state, and two sign-in routes wording it
# differently would tell a person the two doors closed for different reasons.
from gateway.api.routes.auth_session import MAINTENANCE_MODE_REFUSAL
from gateway.core.config import GatewayConfig
from gateway.core.database import DATABASE_ERRORS
from gateway.exceptions import TenancyError
from gateway.exceptions.identity_exceptions import PasskeysNotConfiguredError
from gateway.models.tenancy import (
    MAX_WEBAUTHN_CREDENTIAL_NAME,
    WebAuthnCredentialPublic,
    WebAuthnCredentialsPublic,
    WebAuthnCredentialUpdate,
)
from gateway.services.dashboard_session_service import (
    apply_session_cookie,
    request_is_https,
)
from gateway.services.identity import SignInChange, SignInChangeDetails
from gateway.services.maintenance_mode_service import is_maintenance_mode
from gateway.services.tenancy import report_sign_in, webauthn_service

router = APIRouter(prefix="/auth/webauthn", tags=["auth"])


class CeremonyOptions(BaseModel):
    """The `PublicKeyCredentialCreationOptions`/`RequestOptions` a browser needs.

    Passed through as an opaque object rather than modeled field by field. The
    shape is the W3C's, the browser is the only consumer, and it is what
    ``navigator.credentials`` is handed verbatim after the two base64url fields
    are decoded. Restating it here would produce a second, slightly wrong copy
    of a spec this deployment does not own, and every field the library adds
    later would have to be added again to keep the client from dropping it.
    """

    model_config = {"extra": "allow"}


class RegisterPasskeyRequest(BaseModel):
    """A completed registration ceremony, with the label to file it under."""

    credential: dict[str, Any] = Field(description="The browser's PublicKeyCredential, serialized.")
    name: str | None = Field(
        default=None,
        max_length=MAX_WEBAUTHN_CREDENTIAL_NAME,
        description=(
            "What to call this passkey in the credential list. Optional: an unnamed one is "
            "numbered rather than refused, so a browser that offers no prompt still works."
        ),
    )


class AuthenticatePasskeyRequest(BaseModel):
    """A completed sign-in ceremony."""

    credential: dict[str, Any] = Field(description="The browser's PublicKeyCredential assertion, serialized.")


class ReauthenticatePasskeyRequest(BaseModel):
    """A completed re-authentication ceremony, answered with one of the caller's own passkeys."""

    credential: dict[str, Any] = Field(description="The browser's PublicKeyCredential assertion, serialized.")


class PasskeySessionResponse(BaseModel):
    """A dashboard session minted by a passkey (the token travels only in the cookie).

    The same three fields ``POST /api/v1/auth/session`` answers, deliberately: the
    dashboard's sign-in path does not care which credential got it here.
    """

    expires_at: datetime = Field(description="When the session cookie stops being accepted.")
    user_id: uuid.UUID = Field(description="The identity this session speaks for.")
    active_organization_id: uuid.UUID | None = Field(
        description=(
            "The organization that identity is acting in, which scopes every tenancy surface. "
            "Null when it is an active member of none, as an invitee who has not accepted yet is not."
        )
    )


def require_passkey_support(config: Annotated[GatewayConfig, Depends(get_config)]) -> None:
    """Refuse up front on a deployment with no relying party, and say which setting.

    A dependency rather than a check inside each handler, and rendered here
    rather than left to the tenancy error handler, for the reason
    ``_public_auth.mail_unavailable`` gives: that handler blanks the message of
    every error carrying a status of 500 or above, which is right for the errors
    that describe a deployment failure the caller cannot act on and wrong for
    this one, where the missing setting is exactly what the operator needs to
    read.

    Applied to the four ceremony endpoints only. Listing, renaming and deleting
    a passkey need no ceremony, and a deployment whose relying-party ID was
    changed or lost is precisely when somebody needs to see the rows it orphaned
    and clear them out.
    """
    try:
        webauthn_service.require_relying_party(config)
    except PasskeysNotConfiguredError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from None


async def _commit(db: AsyncSession, what: str) -> None:
    """Commit, or turn a database failure into a 500 that leaks nothing.

    Shared by all five writers here so the rollback and the log line are not
    written five times; the message names the operation, because the exception
    itself never reaches the caller.
    """
    try:
        await db.commit()
    except DATABASE_ERRORS as exc:
        await db.rollback()
        raise database_error(what, exc) from None


@router.post("/register/options", response_model=CeremonyOptions, dependencies=[Depends(require_passkey_support)])
async def registration_options(
    identity: CurrentIdentity,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    security: AccountSecurityServiceDep,
    session_hash: CallerSessionHash,
) -> Any:
    """Start registering a passkey for the signed-in identity.

    A POST rather than a GET even though it reads like one: it issues a
    server-side challenge and writes it, so it is not safe to repeat, cache, or
    prefetch.

    Refused with 403 and the code ``reauthentication_required`` when the caller's
    session was neither started nor re-proved in the last five minutes. Only this
    half asks: the registration that follows needs a challenge issued here to the
    same identity, so it cannot be reached without passing this check.
    """
    await security.require_recent_authentication(identity, session_token_hash=session_hash)
    options = await webauthn_service.begin_registration(db, config, identity)
    await _commit(db, "issue a passkey registration challenge")
    return options


@router.post(
    "/register",
    response_model=WebAuthnCredentialPublic,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_passkey_support)],
)
async def register_passkey(
    body: RegisterPasskeyRequest,
    request: Request,
    identity: CurrentIdentity,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    security: AccountSecurityServiceDep,
) -> Any:
    """Verify a registration ceremony and store the passkey it produced.

    The account's owner is mailed a notice of the new passkey, with its time and
    the IP address it came from, where this deployment can deliver mail.
    """
    credential = await webauthn_service.finish_registration(db, config, identity, body.credential, body.name)
    await _commit(db, "store a registered passkey")
    public = webauthn_service.to_public(credential, relying_party_id=credential.rp_id)
    security.notify_sign_in_change(
        identity,
        SignInChange.PASSKEY_ADDED,
        client_ip=caller_ip(request),
        details=SignInChangeDetails(passkey_name=credential.name),
    )
    return public


@router.post("/authenticate/options", response_model=CeremonyOptions, dependencies=[Depends(require_passkey_support)])
async def authentication_options(
    request: Request,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> Any:
    """Start a passkey sign-in. Public, throttled, and names no credentials.

    The options carry no ``allowCredentials``, so this publishes nothing about
    who holds a passkey here; see ``webauthn_service.begin_authentication``.
    """
    throttle_public_auth(request)
    options = await webauthn_service.begin_authentication(db, config)
    await _commit(db, "issue a passkey sign-in challenge")
    return options


@router.post("/authenticate", response_model=PasskeySessionResponse, dependencies=[Depends(require_passkey_support)])
async def authenticate_passkey(
    body: AuthenticatePasskeyRequest,
    request: Request,
    response: Response,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    identities: IdentityServiceDep,
    growth: GrowthSignalPortDep,
    background_tasks: BackgroundTasks,
) -> Any:
    """Verify an assertion and set the HttpOnly session cookie.

    The session is bound to the identity whose passkey signed, exactly as a
    password sign-in binds one to the identity that authenticated, so every
    request it later authenticates resolves the same caller.

    A refusal is counted like the other sign-in failures
    (``record_auth_failure``) and answered as a 401 by the tenancy error
    handler. Unlike the password path there is no separate post-failure
    throttle: this route is throttled unconditionally on the way in, because
    unlike a password there is no legitimate caller here whose correct
    credential must never be blocked (a passkey ceremony is one round trip a
    browser drives, not something a person retries by hand).

    **Maintenance mode freezes this the way it freezes the password sign-in.**
    The freeze is on starting a session, not on a credential, so a passkey has
    to answer to it or the switch is bypassable by anybody holding one, which is
    the whole population it exists to hold off during a redeploy. Refused before
    the assertion is verified, so a frozen deployment does no crypto and counts
    no auth failure: nobody failed to authenticate, the gateway declined to try.
    """
    throttle_public_auth(request)
    if await is_maintenance_mode(db):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=MAINTENANCE_MODE_REFUSAL,
        )
    try:
        identity = await webauthn_service.finish_authentication(db, config, body.credential)
    except TenancyError:
        record_auth_failure("invalid_passkey")
        raise
    try:
        signed_in = await identities.sign_in(identity, asserted_email=None)
    except DATABASE_ERRORS as exc:
        raise database_error("persist a dashboard session on a passkey sign-in", exc) from None
    await report_sign_in(growth, identity, background_tasks=background_tasks)
    apply_session_cookie(
        response, signed_in.session_token, signed_in.session_expires_at, secure=request_is_https(request)
    )
    return PasskeySessionResponse(
        expires_at=signed_in.session_expires_at,
        user_id=identity.id,
        active_organization_id=signed_in.active_organization_id,
    )


@router.post(
    "/reauthenticate/options",
    response_model=CeremonyOptions,
    dependencies=[Depends(require_passkey_support)],
)
async def reauthentication_options(
    identity: CurrentIdentity,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> Any:
    """Start confirming, with a passkey, that the signed-in caller is still who they were.

    The options name the caller's own passkeys, so a browser offers only those.
    Refused with 400 when the caller holds no passkey this deployment can verify;
    such a caller re-proves with ``POST /api/v1/auth/password/reauthenticate`` or by
    signing in again.
    """
    options = await webauthn_service.begin_reauthentication(db, config, identity)
    await _commit(db, "issue a passkey re-authentication challenge")
    return options


@router.post(
    "/reauthenticate",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_passkey_support)],
)
async def reauthenticate_with_passkey(
    body: ReauthenticatePasskeyRequest,
    identity: CurrentIdentity,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    security: AccountSecurityServiceDep,
    session_hash: CallerSessionHash,
) -> None:
    """Confirm the signed-in caller with one of their own passkeys.

    On success the caller's session counts as recently proved for the next five
    minutes, which is what adding or removing a passkey and turning password
    sign-in off ask for. A passkey that is not the caller's, or an assertion that
    does not verify, is a 400 rather than a 401: the session is still valid.
    Unthrottled, unlike the password route: a signature cannot be guessed.
    """
    await webauthn_service.finish_reauthentication(db, config, identity, body.credential)
    await _commit(db, "record a passkey re-authentication")
    await security.record_reauthentication(identity, session_token_hash=session_hash)


@router.get("/credentials", response_model=WebAuthnCredentialsPublic)
async def list_passkeys(
    identity: CurrentIdentity,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> Any:
    """The caller's own passkeys. Never anybody else's, and never key material.

    Deliberately *not* behind ``require_passkey_support``, and not filtered to
    the current relying-party ID. A deployment that has changed or lost that ID
    still holds the rows registered under the old one, and refusing to list them
    would leave somebody looking at an empty page with no way to clean up and no
    hint as to why. Each row carries ``is_usable`` instead, so an orphan is
    visible, explained, and deletable.
    """
    relying_party = config.webauthn_relying_party
    credentials = await webauthn_service.list_credentials(db, identity.id)
    data = [
        webauthn_service.to_public(credential, relying_party_id=relying_party.rp_id if relying_party else None)
        for credential in credentials
    ]
    return WebAuthnCredentialsPublic(data=data, count=len(data))


@router.patch("/credentials/{credential_id}", response_model=WebAuthnCredentialPublic)
async def rename_passkey(
    credential_id: uuid.UUID,
    body: WebAuthnCredentialUpdate,
    identity: CurrentIdentity,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> Any:
    """Relabel one of the caller's passkeys, which is all that is editable.

    Ungated like the list, and for the same reason: naming an orphan before
    deleting it is not something a lost relying-party ID should prevent.
    """
    credential = await webauthn_service.rename_credential(db, identity.id, credential_id, body.name)
    await _commit(db, "rename a passkey")
    relying_party = config.webauthn_relying_party
    return webauthn_service.to_public(credential, relying_party_id=relying_party.rp_id if relying_party else None)


@router.delete("/credentials/{credential_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_passkey(
    credential_id: uuid.UUID,
    request: Request,
    identity: CurrentIdentity,
    security: AccountSecurityServiceDep,
    session_hash: CallerSessionHash,
) -> None:
    """Remove one of the caller's passkeys.

    Needs a recent sign-in or re-authentication, like registering one (403,
    ``reauthentication_required``). Refused with 409 and the code
    ``last_sign_in_method`` when the passkey is the account's only way in: no
    password, no other passkey this deployment can verify, and no provider it can
    still sign in through. A passkey registered under a relying party this
    deployment no longer serves signs nobody in, so it can always be removed.

    The account's owner is mailed a notice of the removal, with its time and the
    IP address it came from, where this deployment can deliver mail.
    """
    await security.remove_passkey(
        identity, credential_id, session_token_hash=session_hash, client_ip=caller_ip(request)
    )
