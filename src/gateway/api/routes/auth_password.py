"""This route only acts on the caller's own identity, and an identity a provider signs in is refused
a first password.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps import CurrentIdentity, OIDCConnectionServiceDep, get_db, verify_master_key
from gateway.core.addresses import MAX_STORED_ADDRESS_LENGTH
from gateway.exceptions.identity_exceptions import CurrentPasswordRequiredError, EmailChangeNotSupportedError
from gateway.models.identity import AddressAuthority
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME, hash_session_token
from gateway.services.password_service import MIN_PASSWORD_LENGTH
from gateway.services.tenancy.email_address import validated_email
from gateway.services.tenancy.provisioning_service import load_bootstrap_identity
from gateway.services.tenancy.user_service import set_password, update_password

# Deliberately generous: the 72-byte limit is counted in bytes and its readable refusal comes from
# validate_new_password.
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
    # The column is varchar(255), so a longer address would be a 500 from the driver.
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

    Refused with 409 for an account that signs in through a provider and holds no
    password: the provider it names is how that account signs in, so this route
    does not give it a password as well. An account that holds both already can
    still change the password it has.

    Every other session this identity holds ends, the caller's own excepted, so
    a cookie stolen before the change does not outlive it.
    """
    by_master_key = master_key is not None
    keep_session = _caller_session_hash(request, by_master_key=by_master_key)
    # Compare with strip().lower() on both sides: stored rows may carry any casing, and
    # validated_email would raise on a malformed one.
    if body.email is not None and identity.email is not None:
        if validated_email(body.email) != identity.email.strip().lower():
            raise EmailChangeNotSupportedError
        body = body.model_copy(update={"email": None})
    # Resolved before the write: set_password and update_password commit, and a failing read
    # afterwards would turn a landed change into a 500.
    operator = await load_bootstrap_identity(db)
    claims_the_deployment = operator is not None and operator.id == identity.id
    was_already_claimed = operator is not None and operator.hashed_password is not None

    if identity.hashed_password is not None and not by_master_key:
        if body.current_password is None:
            raise CurrentPasswordRequiredError
        await update_password(
            db,
            identity,
            current_password=body.current_password,
            new_password=body.new_password,
            sso_enforcement=connections,
            keep_session_token_hash=keep_session,
        )
    else:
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
    assert identity.email is not None
    return PasswordResponse(
        email=identity.email,
        master_key_sign_in_retired=was_already_claimed or claims_the_deployment,
    )


def _caller_session_hash(request: Request, *, by_master_key: bool) -> str | None:
    """None for a header-authenticated caller: a cookie riding along on such a request is not the
    caller's session.
    """
    if by_master_key:
        return None
    token = request.cookies.get(SESSION_COOKIE_NAME)
    return hash_session_token(token) if token else None


__all__ = ["router"]
