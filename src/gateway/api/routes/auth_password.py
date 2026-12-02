"""Setting and changing the password a dashboard sign-in uses.

One endpoint, ``PUT /api/v1/auth/password``, and it always acts on the caller's own
identity. There is deliberately no way here for an admin to set somebody else's
password: an address on the roster with no password is an identity waiting for
the signup and reset flows in #650, not one an operator should be able to take
over.

**Claiming a deployment.** First boot leaves a deployment with an
operator identity that has no address and no password
(`gateway.services.tenancy.provisioning_service`), and with the master key still
accepted as the dashboard login. The first call here *by that identity* supplies
an address and a password, and that single act is what retires master-key
sign-in and turns email and password into the steady-state login
(mozilla-ai/otari-ai#1716). Nothing schedules it and nothing expires: a
deployment that never claims goes on signing in with the master key
indefinitely, including one where every member has since set a password of their
own, because the credential this retires resolves to the operator and to nobody
else (#702).

**Which proof is required, and why it differs.** The table is small and every
row has a reason:

| Caller | Identity has a password | Required |
| --- | --- | --- |
| Master key, in a header | no | nothing further: the claim |
| Master key, in a header | yes | nothing further: operator recovery |
| Session cookie | no | nothing further: the session itself is the proof |
| Session cookie | yes | the current password |

A cookie-authenticated caller with no password is the ordinary state of somebody
who signs in through Google, GitHub or a passkey, and of a roster entry that
never set one. There is no old password to prove, and the session in hand is
already a completed sign-in, so this is where such an identity gains a password
rather than a wall it cannot get past (mozilla-ai/otari-ai#2099). The dashboard
renders that form from ``has_password`` on the membership context's ``caller``,
which is the same question asked ahead of the request.

**Gaining a password from a session needs a recent proof.** The third row of the
table is a way in being added on the strength of a cookie, so it asks, like
adding a passkey does, that the session was started or re-proved in the last few
minutes (``AccountSecurityService``). The unclaimed deployment's first claim is
exempt: its operator has nothing to re-prove with yet.

**Turning password sign-in off.** ``DELETE`` removes the caller's password once
they hold a passkey this deployment can verify, after the same recent proof.
``POST /reauthenticate`` is how a caller re-proves a session with the password.

**Checking a password from a session is throttled.** The fourth row of the table
and ``POST /reauthenticate`` each check a password on the strength of a cookie,
and a cookie works from any address. So each check counts against the calling IP
*and* the account, which caps the guesses someone holding a stolen cookie gets
however many addresses they spread them over.

The master key never has to present the current one because it is the
deployment-wide credential: a caller holding it can already do anything the
management API can, so demanding a password they have forgotten would lock the
dashboard while leaving the API open. That is what keeps this change from being
able to strand an operator, and it is why no separate reset endpoint is needed
before #650 ships one for people who hold no master key.
"""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Request, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps import (
    AccountSecurityServiceDep,
    CallerSessionHash,
    CurrentIdentity,
    OIDCConnectionServiceDep,
    get_db,
    verify_master_key,
)
from gateway.api.routes._helpers import caller_ip
from gateway.api.routes._public_auth import throttle_public_auth
from gateway.core.addresses import MAX_STORED_ADDRESS_LENGTH
from gateway.exceptions.identity_exceptions import CurrentPasswordRequiredError, EmailChangeNotSupportedError
from gateway.models.identity import AddressAuthority
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME, hash_session_token
from gateway.services.identity import SignInChange
from gateway.services.password_service import MAX_PASSWORD_BYTES, MIN_PASSWORD_LENGTH
from gateway.services.tenancy.email_address import validated_email
from gateway.services.tenancy.provisioning_service import load_bootstrap_identity
from gateway.services.tenancy.user_service import set_password, update_password

# Auth is declared on the router rather than left to arrive through
# ``CurrentIdentity``, matching `organizations.py`: the credential check is then
# a property of the route and not of an argument a handler could forget.
# A deliberately generous ceiling, and deliberately *not* ``MAX_PASSWORD_BYTES``.
# The real limit is counted in bytes, so the readable refusal ("at most 72 bytes;
# accented characters count for more than one") has to come from
# ``validate_new_password`` in the service rather than from a character count here.
# A schema bound of 72 would pre-empt it with a less useful 422 and would refuse
# a 73-character password with the wrong explanation. This bound exists only to
# stop an absurd body being buffered and hashed, which is a different job from
# the policy. The sign-in schema bounds its own password at ``MAX_PASSWORD_BYTES``
# for the opposite reason: nothing longer could match a stored hash, so there is
# no policy message to preserve there.
_MAX_SUBMITTED_PASSWORD = 1024

router = APIRouter(
    prefix="/auth/password",
    tags=["auth"],
    dependencies=[Depends(verify_master_key)],
)


class SetPasswordRequest(BaseModel):
    """Set or change the signed-in identity's password.

    The example is the first-boot claim, because that is the call an operator
    makes first and the one whose required fields are not obvious from the
    schema: ``email`` is optional here in general and *required* when the
    identity has no address yet. Without it a request body built from the spec
    carries only ``new_password``, which is the one shape that cannot complete the flow
    the docs walk through.
    """

    model_config = {
        "json_schema_extra": {
            "example": {
                "email": "operator@example.com",
                "new_password": "a-real-password",
            }
        }
    }

    new_password: str = Field(
        min_length=MIN_PASSWORD_LENGTH,
        max_length=_MAX_SUBMITTED_PASSWORD,
        description=(
            "The password to sign in with from now on. At least "
            f"{MIN_PASSWORD_LENGTH} characters, and at most 72 bytes, which is bcrypt's ceiling."
        ),
    )
    current_password: str | None = Field(
        default=None,
        max_length=_MAX_SUBMITTED_PASSWORD,
        description=(
            "The password being replaced. Required when the identity already has one and the "
            "request is authenticated by the session cookie; ignored when the master key is sent "
            "in a header, which needs no proof of the old password (it still needs `email` when "
            "the identity has no sign-in address yet)."
        ),
    )
    # The column is ``varchar(255)``, so a longer address is a 500 from the
    # driver rather than a refusal the caller can read. This bounds the raw
    # value; ``validated_email`` bounds the normalized one, which is a different
    # number when lower-casing lengthens the string.
    email: str | None = Field(
        default=None,
        max_length=MAX_STORED_ADDRESS_LENGTH,
        description=(
            "The address to sign in with. Required when the identity has none, which is the state "
            "first boot leaves the operator in, including when the master key is what authenticates "
            "the call. Resubmitting the address the identity already holds is accepted and ignored; "
            "only a *different* address is refused, because changing one is not supported yet. It is always the "
            "caller's own address, the operator's when the master key authenticates the call, and never names "
            "another account."
        ),
    )


class ReauthenticatePasswordRequest(BaseModel):
    """The caller's current password, to re-prove their session with."""

    current_password: str = Field(max_length=MAX_PASSWORD_BYTES, description="The account's current password.")


class PasswordResponse(BaseModel):
    """What the identity signs in with now."""

    email: str = Field(description="The address this identity signs in with.")
    master_key_sign_in_retired: bool = Field(
        description=(
            "Whether POST /api/v1/auth/session has stopped accepting the master key as a dashboard "
            "login. True once the operator identity has a password, which is what claiming the "
            "deployment means; a member setting their own password leaves an unclaimed deployment "
            "on the master key. Either way the master key stays the credential for the management API."
        )
    )


@router.put("")
async def set_dashboard_password(
    body: SetPasswordRequest,
    request: Request,
    identity: CurrentIdentity,
    db: Annotated[AsyncSession, Depends(get_db)],
    master_key: Annotated[str | None, Depends(verify_master_key)],
    connections: OIDCConnectionServiceDep,
    security: AccountSecurityServiceDep,
) -> PasswordResponse:
    """Set or change the password the caller signs in to the dashboard with.

    Always the caller's own identity. Supply ``email`` when it has no sign-in
    address yet, which is the state first boot leaves the operator in, and
    ``current_password`` when it already has a password and the request is
    authenticated by the session cookie. The master key in a header is what
    excuses ``current_password``, which is how a forgotten password is
    recovered; it does not excuse ``email``, because an identity with no address
    has nothing to sign in with whoever is asking. The operator setting a password
    for the first time retires master-key sign-in on this deployment.

    With the master key the caller is the deployment's operator, so an ``email``
    sent then is the operator's own sign-in address: on an unclaimed deployment it
    claims the deployment with that address. This never sets another account's
    password; an address another account holds is refused with 409. To help a
    member who forgot their password, send them a link with
    ``POST /api/v1/admin/users/{user_id}/password-link``.

    Every other session this identity holds ends, the caller's own excepted, so
    a cookie stolen before the change does not outlive it. The account's owner
    is mailed a notice of the change, with its time and the IP address it came
    from, where this deployment can deliver mail; claiming the deployment is
    setup rather than a change, and sends none.

    Checking ``current_password`` is throttled per client IP and per account
    (429), sharing the account's budget with ``POST /reauthenticate``.

    Setting a first password from a session needs that session to have been
    started or re-proved in the last five minutes (403,
    ``reauthentication_required``), except for the unclaimed deployment's first
    claim.
    """
    # ``verify_master_key`` returns the raw key when the request was
    # header-authenticated and None when the session cookie authenticated it, so
    # this is the "does the caller hold the deployment credential" signal the
    # table in the module docstring turns on, rather than a re-read of the
    # headers here.
    by_master_key = master_key is not None
    keep_session = _caller_session_hash(request, by_master_key=by_master_key)
    # Resubmitting the address the identity already holds is not a change, and
    # refusing it would break any client that keeps one form for both claiming
    # and changing a password. Normalized on both sides, because the stored
    # value is only lower-cased when this tree wrote it: a row from a
    # convergence backfill or from an operator's own SQL can carry any casing,
    # which ``UserRepository.get_by_email`` already accounts for, and comparing
    # a normalized candidate against a raw column would refuse an identity its
    # own address.
    #
    # The stored side gets ``.strip().lower()`` and not ``validated_email``,
    # matching how ``get_by_email`` normalizes its argument. Running the shape
    # check over a column value would raise ``InvalidEmailError`` for a stored
    # address that is malformed or over-width once normalized, which tells a
    # caller who submitted a perfectly good address that theirs is invalid, and
    # quotes the stored one back at them. Those rows are exactly the ones this
    # comparison exists for, so it must not be the thing that refuses them.
    if body.email is not None and identity.email is not None:
        if validated_email(body.email) != identity.email.strip().lower():
            raise EmailChangeNotSupportedError
        body = body.model_copy(update={"email": None})
    # Resolved *before* the write, not read back after it. ``set_password`` and
    # ``update_password`` each commit, so a read placed after that commit can
    # fail on its own and turn a change that already landed into a 500; the
    # caller would then retry with a ``current_password`` that is no longer the
    # current one. Nothing about the answer needs the write to have happened:
    # the operator either already holds a password, or this very call is the one
    # giving them one, and no other identity's password moves the switch (#702).
    operator = await load_bootstrap_identity(db)
    claims_the_deployment = operator is not None and operator.id == identity.id
    was_already_claimed = operator is not None and operator.hashed_password is not None
    # Read before the write changes them. The first claim, and an account given its
    # address by this very call, are being set up rather than changed: nobody to warn.
    change = SignInChange.PASSWORD_CHANGED if identity.hashed_password is not None else SignInChange.PASSWORD_TURNED_ON
    warn_owner = identity.email is not None and not (claims_the_deployment and not was_already_claimed)

    if identity.hashed_password is not None and not by_master_key:
        if body.current_password is None:
            raise CurrentPasswordRequiredError
        _throttle_password_check(request, identity.id)
        await update_password(
            db,
            identity,
            current_password=body.current_password,
            new_password=body.new_password,
            sso_enforcement=connections,
            keep_session_token_hash=keep_session,
        )
    else:
        if not (claims_the_deployment and not was_already_claimed):
            await security.require_recent_authentication(identity, session_token_hash=keep_session)
        # An account with no address is not evidence of deployment authority: an account
        # provisioned by an organization's own connection holds none either. So the
        # authority is derived from what the caller actually proved rather than from the
        # state of the account, and a session records an address nobody has proved.
        holds_deployment_authority = by_master_key or (claims_the_deployment and not was_already_claimed)
        await set_password(
            db,
            identity,
            new_password=body.new_password,
            sso_enforcement=connections,
            authority=AddressAuthority.OPERATOR if holds_deployment_authority else AddressAuthority.SESSION,
            email=body.email,
            keep_session_token_hash=keep_session,
        )
    assert identity.email is not None  # guaranteed by set_password
    if warn_owner:
        await security.notify_sign_in_change(identity, change, client_ip=caller_ip(request))
    # Derived rather than hardcoded True: this route acts on the caller's own
    # identity, and only the operator's password retires master-key sign-in
    # (#702). A member changing theirs on an unclaimed deployment answers False,
    # which is what stops the dashboard telling them it retired a login that is
    # still the only one their operator has.
    return PasswordResponse(
        email=identity.email,
        master_key_sign_in_retired=was_already_claimed or claims_the_deployment,
    )


@router.delete("", status_code=status.HTTP_204_NO_CONTENT)
async def remove_dashboard_password(
    request: Request,
    identity: CurrentIdentity,
    security: AccountSecurityServiceDep,
    session_hash: CallerSessionHash,
) -> None:
    """Turn password sign-in off for the caller's own account.

    The account must hold a passkey this deployment can verify (409,
    ``last_sign_in_method``), and the caller's session must have been started or
    re-proved in the last five minutes (403, ``reauthentication_required``). The
    deployment operator's password cannot be removed, because it is what keeps
    master-key sign-in to the dashboard retired (409).

    Every other session the account holds ends, the caller's own excepted, and
    so does every personal access token, as a password change ends them. A
    password can be set again with ``PUT``, or through an emailed reset link,
    which is how an account that has lost its passkeys gets back in.

    The account's owner is mailed a notice of the change, with its time and the
    IP address it came from, where this deployment can deliver mail.
    """
    await security.remove_password(identity, session_token_hash=session_hash, client_ip=caller_ip(request))


@router.post("/reauthenticate", status_code=status.HTTP_204_NO_CONTENT)
async def reauthenticate_with_password(
    body: ReauthenticatePasswordRequest,
    request: Request,
    identity: CurrentIdentity,
    security: AccountSecurityServiceDep,
    session_hash: CallerSessionHash,
) -> None:
    """Confirm the signed-in caller with their password.

    On success the caller's session counts as recently proved for the next five
    minutes. A wrong password is a 400, not a 401, so a browser client does not
    read it as having been signed out; the route is throttled per client IP and
    per account, so a session cannot be used to guess the password at speed,
    from one address or from many.
    """
    _throttle_password_check(request, identity.id)
    await security.reauthenticate_with_password(
        identity, session_token_hash=session_hash, password=body.current_password
    )


def _throttle_password_check(request: Request, account_id: uuid.UUID) -> None:
    """Count a password check made from a session against the calling IP and against the account.

    Both, because the session cookie that authenticates the check works from any
    address: an IP budget alone gives whoever holds a stolen cookie a fresh one per
    address they can send from. The account's key cannot collide with an IP's.

    Raises:
        HTTPException: 429 once either budget is spent.
    """
    throttle_public_auth(request)
    limiter = getattr(request.app.state, "public_auth_rate_limiter", None)
    if limiter is not None:
        limiter.check(f"account:{account_id}")


def _caller_session_hash(request: Request, *, by_master_key: bool) -> str | None:
    """The stored hash of the caller's own session, so the change does not sign them out.

    None for a header-authenticated caller. A request carrying header
    credentials is never authenticated by its cookie (``get_session_identity``
    refuses to look), so a cookie that happens to ride along on such a request
    is not "the caller's session" and gets no exemption.
    """
    if by_master_key:
        return None
    token = request.cookies.get(SESSION_COOKIE_NAME)
    return hash_session_token(token) if token else None


__all__ = ["router"]
