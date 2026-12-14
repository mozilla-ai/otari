"""Signup, email verification, and resending a verification link.

Deliberately public, the same reasoning ``invitations.py`` gives its two
routes: the person completing signup or opening a verification link holds no
master key and no session yet, and the token or address in the request is
their whole proof of anything here.

What signup may do depends on the invitation the request names and on
``open_signup``. An invitation that allows an account creates one whatever that
setting says. With no invitation and the setting off, the default, signup only
ever claims an identity an organization still wants, an active member or an
invitee with a pending invitation, and creates nothing from nothing. With it on,
an address no organization wants is registered instead, with an organization of
its own. See ``user_service.create_user_for_signup``'s own docstring.

Either way it is enumeration-safe the same way resend and reset-request are: the
response never says whether the address was unknown, already claimed, or
genuinely just claimed.
"""

from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, Request
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps import (
    GrowthSignalPortDep,
    IdentityServiceDep,
    MembershipOrganizationServiceDep,
    OrganizationServiceDep,
    SignupAddressPortDep,
    SignupChallengePortDep,
    SignupInvitePortDep,
    UnitOfWorkDep,
    get_config,
    get_db,
)
from gateway.api.routes._public_auth import (
    count_failed_verification,
    mail_unavailable,
    refuse_exhausted_verification_attempts,
    signup_origin,
    throttle_public_auth,
)
from gateway.core.addresses import MAX_STORED_ADDRESS_LENGTH
from gateway.core.config import GatewayConfig
from gateway.exceptions.identity_exceptions import SignupChallengeFailedError, VerificationTokenInvalidError
from gateway.models.tenancy import MAX_FULL_NAME_LENGTH
from gateway.services.mail import MailNotConfiguredError
from gateway.services.tenancy import report_new_account
from gateway.services.tenancy.user_service import (
    SignupSubmission,
    create_user_for_signup,
    resend_verification_email,
    verify_email,
)

router = APIRouter(prefix="/auth", tags=["auth"])

# A generous sanity ceiling on the submitted password, not the policy: the
# policy (length, bcrypt's 72-byte ceiling) is enforced in the service so its
# message survives, matching auth_password.py's own ``_MAX_SUBMITTED_PASSWORD``.
_MAX_SUBMITTED_PASSWORD = 1024
# A generated token is ~43 characters (``secrets.token_urlsafe(32)``); this is a
# sanity ceiling on the request body, not a format, matching the master key
# bound in ``auth_session.CreateSessionRequest``.
_MAX_SUBMITTED_TOKEN = 512
# A CAPTCHA token runs to a few kilobytes (Cloudflare Turnstile documents 2048 characters at most).
_MAX_SUBMITTED_CHALLENGE_TOKEN = 4096


class SignupRequest(BaseModel):
    """Set a password for an address, claiming or registering it."""

    email: str = Field(
        max_length=MAX_STORED_ADDRESS_LENGTH,
        description=(
            "The address to sign in with. Where this deployment keeps signup closed, an address an "
            "organization still wants: an active member, or an invitee with a pending invitation. "
            "Any address where the bootstrap reports open_signup."
        ),
    )
    password: str = Field(
        min_length=8,
        max_length=_MAX_SUBMITTED_PASSWORD,
        description="The password to sign in with once verified. At least 8 characters, at most 72 bytes.",
    )
    full_name: str | None = Field(
        default=None, max_length=MAX_FULL_NAME_LENGTH, description="Filled in only if not already set."
    )
    terms_accepted: bool = Field(
        default=False,
        description=(
            "Whether the caller accepted this deployment's terms. Required where the bootstrap reports a terms_url."
        ),
    )
    invite: str | None = Field(
        default=None,
        max_length=_MAX_SUBMITTED_TOKEN,
        description=(
            "An invitation token from a link emailed to this address. Where it names the same address, the "
            "account is verified at once and no verification email is sent."
        ),
    )
    challenge_token: str | None = Field(
        default=None,
        max_length=_MAX_SUBMITTED_CHALLENGE_TOKEN,
        description=(
            "Proof from the deployment's signup challenge, such as a CAPTCHA token. Ignored where the "
            "deployment asks for none. At most 4096 characters: a longer value is refused with 422 "
            "whatever the deployment asks for."
        ),
    )


class SignupResponse(BaseModel):
    """The same message whether or not the address had anything to claim."""

    message: str = Field(description="What the caller should do next.")
    verified: bool = Field(
        default=False,
        description="The account is verified already, through its invitation, so the caller can sign in now.",
    )


class VerifyEmailRequest(BaseModel):
    token: str = Field(max_length=_MAX_SUBMITTED_TOKEN, description="The token from the verification link.")
    password: str = Field(
        max_length=_MAX_SUBMITTED_PASSWORD,
        description=(
            "The password chosen at signup. The link verifies the address only together with it, "
            "so a link that reaches someone who did not sign up verifies nothing."
        ),
    )


class VerifyEmailResponse(BaseModel):
    email: str = Field(description="The address that is now verified.")


class ResendVerificationRequest(BaseModel):
    email: str = Field(
        max_length=MAX_STORED_ADDRESS_LENGTH, description="The address to resend a verification link to."
    )


class ResendVerificationResponse(BaseModel):
    message: str = Field(description="The same message whether or not the address has anything to verify.")


# One message per posture, chosen by the deployment's setting and never by the
# address: that is what keeps it enumeration-safe. The closed wording would
# misdescribe an open deployment (where there is no roster to be on) and the
# open wording would promise a closed one an account it will not create.
_SIGNUP_MESSAGE = "If this address is on our roster and unclaimed, check your email to verify it, then sign in."
_OPEN_SIGNUP_MESSAGE = "If this address can be signed up, check your email to verify it, then sign in."
_INVITED_MESSAGE = "Your account is ready. Sign in to continue."
_RESEND_MESSAGE = "If this address is registered and unverified, a verification email is on its way."


@router.post("/signup")
async def signup(
    body: SignupRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    growth: GrowthSignalPortDep,
    invites: SignupInvitePortDep,
    signup_addresses: SignupAddressPortDep,
    challenge: SignupChallengePortDep,
    uow: UnitOfWorkDep,
    organizations: MembershipOrganizationServiceDep,
    identities: IdentityServiceDep,
) -> SignupResponse:
    """Claim a roster identity, register a new one, or do nothing: the response never says which.

    Which of the three this deployment will do is ``open_signup``, published in
    the bootstrap so the page can say so before anyone types an address.

    No session is minted. A newly claimed or registered identity is hard-blocked
    from signing in until it verifies, so there is nothing yet to sign it into.

    Refused with a 400 where the deployment publishes terms and ``terms_accepted``
    is not set, whatever the address. Also refused with a 400 and code
    ``disposable_email_address`` when the deployment's signup policy rejects a
    disposable email domain, including for invited addresses. Refused with a 403
    and code ``signup_verification_required`` when the deployment's signup
    challenge (a CAPTCHA) does not admit ``challenge_token``, before any of that.

    With an ``invite`` that names this address, the account is verified as it is
    created and ``verified`` says so: the invitation reached the mailbox, so a
    verification email would prove nothing more. Only the token's holder learns that.
    """
    throttle_public_auth(request)
    client_ip = request.client.host if request.client else None
    if not await challenge.passes(body.challenge_token, client_ip=client_ip):
        raise SignupChallengeFailedError
    try:
        claimed = await create_user_for_signup(
            db,
            config,
            background_tasks=background_tasks,
            blocked_addresses=identities,
            invites=invites,
            signup_addresses=signup_addresses,
            organizations=organizations,
            submission=SignupSubmission(
                email=body.email,
                password=body.password,
                full_name=body.full_name,
                invite_token=body.invite,
                terms_accepted=body.terms_accepted,
                origin=signup_origin(request, config),
            ),
            uow=uow,
        )
    except MailNotConfiguredError as exc:
        raise mail_unavailable(exc) from None
    await report_new_account(growth, claimed, background_tasks=background_tasks)
    if claimed is not None and claimed.email_verified_at is not None:
        return SignupResponse(message=_INVITED_MESSAGE, verified=True)
    return SignupResponse(message=_OPEN_SIGNUP_MESSAGE if config.open_signup else _SIGNUP_MESSAGE)


@router.post("/verify-email")
async def verify_email_route(
    body: VerifyEmailRequest,
    request: Request,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    organizations: MembershipOrganizationServiceDep,
    identities: IdentityServiceDep,
) -> VerifyEmailResponse:
    """Confirm an address from its verification link and the password chosen at signup, lifting the sign-in gate.

    One refusal for a link that is unknown, expired or spent and for a password
    that does not match, and a refusal consumes nothing. Refusals are counted
    per client IP and answer 429 once over the limit, so a held link cannot be
    used to guess its password; a verification that succeeds is never counted.
    """
    refuse_exhausted_verification_attempts(request)
    try:
        identity = await verify_email(
            db,
            organizations=organizations,
            blocked_addresses=identities,
            token=body.token,
            password=body.password,
            open_signup=config.open_signup,
        )
    except VerificationTokenInvalidError:
        count_failed_verification(request)
        raise
    assert identity.email is not None  # guaranteed: only a claimed identity has a verification token
    return VerifyEmailResponse(email=identity.email)


@router.post("/resend-verification")
async def resend_verification(
    body: ResendVerificationRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    organizations: OrganizationServiceDep,
    identities: IdentityServiceDep,
) -> ResendVerificationResponse:
    """Mail a fresh verification link, or do nothing: the response never says which."""
    throttle_public_auth(request)
    try:
        await resend_verification_email(
            db,
            config,
            organizations=organizations,
            blocked_addresses=identities,
            background_tasks=background_tasks,
            email=body.email,
        )
    except MailNotConfiguredError as exc:
        raise mail_unavailable(exc) from None
    return ResendVerificationResponse(message=_RESEND_MESSAGE)


__all__ = ["router"]
