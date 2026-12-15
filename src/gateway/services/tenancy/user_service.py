"""Password sign-in, signup, and email verification and reset for the reconciled
control plane's identities.

Ported from the platform's ``user_service`` (``authenticate``,
``update_password``, ``create_user_for_signup``, ``verify_email``,
``resend_verification_email``, and the recover/reset password pair, the last
two of which live in the platform's ``login.py`` route rather than its service),
which is where the shape of this comes from. What it is *for* here is narrower,
and settled by mozilla-ai/otari-ai#1716: the master key bootstraps a
deployment and stays its deployment-wide API credential, while a password
against a `gateway.services.dashboard_session_service` session becomes the
steady-state dashboard login. Retiring a login is not retiring a credential, so
nothing here touches what authenticates ``/v1/keys``, ``/v1/users``, or the rest
of the management surface.

Departures from the port, each for a reason that belongs to this edition:

- **Sign-in failures collapse into one error.** See ``InvalidCredentialsError``.
  An unverified email is the one exception, and only once the password has
  already checked out: see ``EmailNotVerifiedError``.
- **A password can be set without proving the old one, by the master key.** That
  is the claim path and the recovery path in one, and it is not a weakening: a
  caller holding the master key can already do anything the management API can
  do, so asking them for a password they have forgotten would only lock the
  dashboard while leaving the API wide open.
- **A deactivated identity does not authenticate.** The platform's
  ``authenticate`` does not check ``is_active``; this one does, so deactivating
  someone ends their access now rather than when their cookie expires, which is
  the rule ``resolve_dashboard_session`` already follows.
- **Signup only ever claims an identity that already exists.** The platform's
  ``create_user_for_signup`` always inserts a new user into a brand-new
  organization; a deployment with no overlay is one tenant with several people in
  it (`organization_service`'s own docstring), so this edition's signup
  completes an identity ``organization_service.invite_active_organization_member_for_user``
  already recorded against an organization, password-less. An address nobody has
  touched is refused rather than onboarded from nothing.
- **Verification and reset tokens are opaque and hashed at rest, not JWTs.**
  ``gateway.core.tokens`` mirrors the shape
  ``organization_service`` already uses for an invitation token: a random
  token handed to the caller once, only its SHA-256 hash stored, an explicit
  expiry column, and single-use enforced by clearing both to ``NULL`` on
  success. The platform's password-reset token is a stateless JWT with no
  persisted record of it, which means it can be replayed any number of times
  until it expires; this port closes that gap rather than carrying it over.

An identity with an address and no password is the normal state for someone an
organization invited (`organization_service`); ``create_user_for_signup`` below
is what gives it a way to sign in.
"""

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from fastapi import BackgroundTasks
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.address_proof import address_values, mark_address_usable, record_address
from gateway.core.config import GatewayConfig
from gateway.core.tokens import generate_token, hash_token, is_shared_token
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.identity_exceptions import (
    CurrentPasswordIncorrectError,
    DisposableEmailAddressError,
    EmailAlreadyInUseError,
    EmailNotVerifiedError,
    FirstPasswordNotAcceptedError,
    InvalidCredentialsError,
    PasswordLinkUnavailableError,
    PasswordNotSetError,
    ResetTokenInvalidError,
    SignInAddressRequiredError,
    TermsNotAcceptedError,
    UnmodifiedPasswordError,
    VerificationPasswordIncorrectError,
    VerificationTokenInvalidError,
)
from gateway.models.identity import AddressAuthority
from gateway.models.tenancy import CallerIdentityPublic, SignInMeans, User
from gateway.ports.growth_signal_port import GrowthSignalPort
from gateway.ports.signup_address_port import SignupAddressPort
from gateway.ports.signup_invite_port import SignupInvitePort
from gateway.repositories.identity import WebAuthnCredentialRepository
from gateway.repositories.tenancy import UserRepository
from gateway.services.dashboard_session_service import revoke_user_dashboard_sessions
from gateway.services.mail import Mailer
from gateway.services.oauth_service import provider_label
from gateway.services.organizations import BlockedAddresses, SsoEnforcement
from gateway.services.password_service import (
    hash_password_async,
    verify_absent_password_async,
    verify_password_async,
)
from gateway.services.tenancy.email_address import validated_email
from gateway.services.tenancy.organization_service import OrganizationService
from gateway.services.tenancy.password_policy import validate_new_password
from gateway.services.tenancy.password_reset_email import render_account_exists_email, render_password_reset_email
from gateway.services.tenancy.provisioning_service import load_bootstrap_identity, password_claims_deployment
from gateway.services.tenancy.verification_email import render_verification_email
from gateway.types.signup_origin import SignupOrigin

# The unique index alembic creates on ``user.email`` (c4b6d8e0f2a3).
_EMAIL_UNIQUE_INDEX = "ix_user_email"

# Fed to ``verify_absent_password_async`` on an enumeration-safe early return
# that has no password of its own to burn the cost against (resend, request a
# reset): the value is never checked against anything, only its length and the
# fixed bcrypt cost matter, so a constant is as good as a real one.
_TIMING_EQUALIZER = "otari:no-op-verification"  # pragma: allowlist secret


async def authenticate(db: AsyncSession, *, email: str, password: str) -> User:
    """Return the identity this address and password authenticate.

    Every failure up to and including a wrong password raises the same
    ``InvalidCredentialsError``, and the ones that have no stored hash to check
    against still pay for one verification, so a caller cannot learn from the
    answer or from its timing which addresses hold an account here.

    A deactivated identity does not authenticate, which matches
    ``resolve_dashboard_session``: deactivating someone has to end their access
    now, not once their current session expires.

    ``EmailNotVerifiedError`` is the one exception to the single-error rule,
    and it is checked only after the password has already been proven correct.
    By then the caller has already demonstrated they hold the account, so
    naming the real reason is not an enumeration leak, the same reasoning that
    lets ``CurrentPasswordIncorrectError`` and ``PasswordNotSetError`` speak
    plainly once a caller has proven something.
    """
    identity = await UserRepository(db).get_by_email(email)
    if identity is None or not identity.is_active or identity.hashed_password is None:
        await verify_absent_password_async(password)
        raise InvalidCredentialsError
    if not await verify_password_async(password, identity.hashed_password):
        raise InvalidCredentialsError
    if identity.email_verified_at is None:
        raise EmailNotVerifiedError
    return identity


async def update_password(
    db: AsyncSession,
    identity: User,
    *,
    current_password: str,
    new_password: str,
    sso_enforcement: SsoEnforcement,
    keep_session_token_hash: str | None = None,
) -> None:
    """Change a password the caller can prove they already hold.

    The port, unchanged in substance: no stored password is a refusal rather
    than an opening, a wrong current password is its own 400, and re-submitting
    the same password is refused rather than silently rehashed.

    NOTE: The password the caller proves must be the one the account holds now, so the account is
    read again before the proof below. Proved against a copy read earlier, a password an operator
    has since replaced still passes, and the write that follows lands after that replacement and
    undoes it.

    NOTE: The hash proved here is handed to ``set_password``, which holds the row to it under a
    lock of its own, so a password replaced between this proof and the write is refused there. No
    lock is taken for the proof: the KDF is slow by design, and on SQLite a row lock is the engine's
    one write lock, so proving under it would hold every other writer in the deployment off for the
    proof's duration and refuse them once their busy timeout elapsed.
    """
    await db.refresh(identity)
    if identity.hashed_password is None:
        raise PasswordNotSetError
    if not await verify_password_async(current_password, identity.hashed_password):
        raise CurrentPasswordIncorrectError
    if current_password == new_password:
        raise UnmodifiedPasswordError
    # NOTE: This records no address, since it supplies none and the identity already
    # holds a password. Stated rather than defaulted, so a change that makes this record
    # one cannot inherit a proof it never earned: proving a password says the caller owns
    # the account, not that they receive mail at the address.
    await set_password(
        db,
        identity,
        new_password=new_password,
        sso_enforcement=sso_enforcement,
        authority=AddressAuthority.SESSION,
        keep_session_token_hash=keep_session_token_hash,
        proved_hash=identity.hashed_password,
    )


async def set_password(
    db: AsyncSession,
    identity: User,
    *,
    new_password: str,
    sso_enforcement: SsoEnforcement,
    authority: AddressAuthority,
    email: str | None = None,
    keep_session_token_hash: str | None = None,
    proved_hash: str | None = None,
) -> None:
    """Set a password without proof of the previous one, and commit.

    Set a password where no proof of a previous one is available: the master key
    in a header, a session on a deployment nobody has claimed, or an identity that
    holds no password yet. The route owns that gate
    (`gateway.api.routes.auth_password`); this function does not re-derive it.

    A first password is refused for an account a provider signs in, which raises
    ``FirstPasswordNotAcceptedError``. Replacing a password the account already
    holds is not that case.

    NOTE: Holding no password is not evidence of deployment authority. An account
    provisioned by an organization's own connection holds none either, so callers
    must state ``authority`` from what the caller proved rather than from the state
    of the identity.

    ``email`` claims a sign-in address for an identity that has none, which is
    the state first boot leaves the operator in. It is refused if another
    identity already holds it, because the column is unique and the address is
    the handle sign-in matches on.

    ``authority`` says what established the address, and only one that proves the
    holder sets ``email_proven_at``. A session proves who is calling and nothing
    about who receives mail at the address, so a claim made with one leaves the
    address usable and unproved: auto-join skips it and another organization can
    neither add nor invite it.

    ``email_verified_at`` is stamped when this call is the one that makes the
    identity able to sign in at all: a first password, or a newly supplied
    address. It records that the address became usable rather than that anyone
    proved it, and both are what the module docstring promises #650 will
    find already satisfied. It deliberately covers the identity adopted from an
    existing tenancy (`docs/access-control.md`), which arrives *with* an address,
    so a claim on it supplies no ``email`` and would otherwise leave the column
    NULL and that operator locked out the day #650 turns the gate on. A later
    password change stamps nothing: proving the current password says the caller
    owns the account, not the address.

    Every other session this identity holds is revoked, ``keep_session_token_hash``
    excepted, so a stolen cookie does not outlive the password it was minted
    under. The caller passes its own session's hash to stay signed in; a
    header-authenticated caller passes nothing and every session ends.

    Any outstanding verification or reset token this identity holds is cleared
    the same way: whichever channel just proved deployment authority over the
    account (a claim, an operator recovery, or a proven current password
    through ``update_password``) is a stronger proof than a bearer link sent to
    an inbox, and a token minted before this change has no reason to survive
    it. Without this, a reset link generated and then overtaken by a password
    change elsewhere (the operator recovers the account before the link is
    opened, say) would still work, letting whoever holds it undo the change.
    """
    validate_new_password(new_password)
    if await sso_enforcement.refuses_every_membership(user=identity):
        raise PasswordLinkUnavailableError(
            "Every organization this account belongs to requires sign-in through its own connection."
        )
    # Hashed before the lock, because it is slow by design and the lock protects nothing it needs.
    hashed_password = await hash_password_async(new_password)
    # Taken after the check above, whose own block commits and would release it. Locked and re-read
    # because the branch below decides from what the account holds: a read that lands before a
    # concurrent provider sign-in commits, with the write after it, moves the date the address
    # became usable.
    users = UserRepository(db)
    await users.lock(identity.id)
    await db.refresh(identity)
    # The caller proved a password against a row this lock did not cover, because the check above
    # commits where no caller holds a block and a commit drops every row lock. So the proof is asked
    # again here, where nothing commits between this read and the write below.
    if proved_hash is not None and identity.hashed_password != proved_hash:
        raise CurrentPasswordIncorrectError
    # Taken before the branch that claims an address, so a refused call records nothing.
    if identity.hashed_password is None and not await users.lock_for_a_first_password(identity.id):
        await db.refresh(identity)
        if identity.oauth_provider is not None:
            raise FirstPasswordNotAcceptedError(provider_label(identity.oauth_provider))
        # A password landed on the row between the read above and the hold, so this call is not a
        # first password any more and the one now on the account has to be proved.
        raise CurrentPasswordIncorrectError
    if email is not None:
        identity.email = await _claimable_email(db, identity, email)
        record_address(identity, now=datetime.now(UTC), authority=authority)
    elif identity.email is None:
        raise SignInAddressRequiredError
    elif identity.hashed_password is None:
        mark_address_usable(identity, now=datetime.now(UTC))
    identity.hashed_password = hashed_password
    identity.email_verification_token_hash = None
    identity.email_verification_token_expires_at = None
    identity.password_reset_token_hash = None
    identity.password_reset_token_expires_at = None
    # The write and the revocation are inside the try together, and that is not
    # tidiness: the revocation issues a DELETE, which autoflushes the pending
    # UPDATE first, so a duplicate address raises *there* rather than at the
    # commit below. Wrapping only the commit looks right and catches nothing,
    # which is what the integration race test pins.
    try:
        db.add(identity)
        await revoke_user_dashboard_sessions(db, identity.id, keep_token_hash=keep_session_token_hash)
        await db.commit()
    except IntegrityError as exc:
        # ``_claimable_email`` is a preflight, not a lock: two claims of the same
        # address can both pass it and the unique index decides between them.
        # The loser reports the conflict its preflight would have reported,
        # rather than a 500.
        await db.rollback()
        if email is not None and _is_email_conflict(exc):
            raise EmailAlreadyInUseError(validated_email(email)) from None
        # Any other constraint is a bug here, not a race a caller can act on.
        # Reporting it as "that address is taken" would be a lie that sends
        # someone chasing the wrong thing.
        raise
    await db.refresh(identity)


async def update_full_name(db: AsyncSession, identity: User, *, full_name: str | None) -> User:
    """Set the name an identity goes by, or clear it, and commit.

    Whitespace is collapsed to single spaces and a value that holds nothing else
    becomes NULL, which is the same state an identity starts in: an invited
    member has no name until somebody supplies one, and going back to that has
    to be reachable from the surface that supplies it. Every reader
    already falls back to the address, so clearing is a choice rather than a
    broken row.
    """
    identity.full_name = _normalized_full_name(full_name)
    db.add(identity)
    await db.commit()
    await db.refresh(identity)
    return identity


async def update_avatar_face(db: AsyncSession, identity: User, *, face: int | None) -> User:
    """Set the preset face an identity is drawn with, or clear it back to the one its id gives it, and commit."""
    identity.avatar_face = face
    db.add(identity)
    await db.commit()
    await db.refresh(identity)
    return identity


async def describe_caller(db: AsyncSession, identity: User) -> CallerIdentityPublic:
    """The identity as it is published to itself, whether or not it belongs to an organization."""
    return CallerIdentityPublic.of(identity, claims_deployment=await password_claims_deployment(db, identity))


def _normalized_full_name(full_name: str | None) -> str | None:
    """Collapse whitespace to single spaces, and a name with nothing else in it to ``None``."""
    return (" ".join(full_name.split()) or None) if full_name else None


async def unverified_identity_is_claimable(
    organizations: OrganizationService, identity: User, *, open_signup: bool
) -> bool:
    """Whether an identity nobody has verified may be claimed or verified on this deployment.

    A verified identity is not this rule's business. Where signup is closed, an
    unverified one is claimable only while it has an active membership or an
    invitation it can still accept: revoking, declining or outliving an
    invitation, or removing the member, leaves the identity behind, and no
    organization still wants it. Every way into an unverified identity asks
    this at the moment it would let someone in, so a link minted while the
    identity was wanted stops working once it is not.
    """
    if open_signup or identity.email_verified_at is not None:
        return True
    return await organizations.has_live_membership(identity.id)


async def forget_unproven_access(db: AsyncSession, user_id: uuid.UUID) -> None:
    """Stage the end of the sessions and passkeys set up before an address was proven.

    For when a proof of the mailbox replaces an address that was unverified, or verified
    on an organization's word alone: whoever chose the password before then may not be the
    person who holds the mailbox. The caller clears the tokens it holds and commits.
    """
    await revoke_user_dashboard_sessions(db, user_id)
    await WebAuthnCredentialRepository(db).delete_for_user(user_id)


async def report_new_account(
    growth: GrowthSignalPort,
    identity: User | None,
    *,
    background_tasks: BackgroundTasks,
    new_account: bool = True,
) -> None:
    """Report an account a claim just made usable to ``GrowthSignalPort`` as a signup, or do nothing.

    Every claim path answers ``None`` on its enumeration-safe refusals, so only a
    genuine claim notifies, and the signal reaches the operator's vendor rather
    than the caller, so it reveals nothing the response hides. ``new_account``
    is false for a sign-in that resolved an account that was already usable.
    """
    if identity is None or not new_account or identity.email is None:
        return
    await growth.record_signup(
        background_tasks=background_tasks,
        user_id=identity.id,
        email=identity.email,
        full_name=identity.full_name,
        created_at=identity.created_at,
    )


async def report_sign_in(growth: GrowthSignalPort, identity: User, *, background_tasks: BackgroundTasks) -> None:
    """Report a dashboard session just committed for ``identity`` to ``GrowthSignalPort``, or do nothing.

    Nothing for an identity with no address, the bootstrap operator's normal state
    (``services/tenancy/provisioning_service``): the address is what a vendor keys a person on.
    """
    if identity.email is None:
        return
    await growth.record_sign_in(
        background_tasks=background_tasks,
        user_id=identity.id,
        email=identity.email,
        signed_in_at=datetime.now(UTC),
    )


@dataclass(frozen=True, slots=True)
class SignupSubmission:
    """The fields one signup submits."""

    email: str
    password: str
    full_name: str | None = None
    invite_token: str | None = None
    terms_accepted: bool = False
    origin: SignupOrigin = SignupOrigin()


class _SignupRefused(Exception):
    """A refusal raised inside the signup's block, so the block rolls back and writes nothing."""


class _SignupRaceLostError(Exception):
    """Another write claimed the address while this signup was hashing its password."""


async def create_user_for_signup(
    db: AsyncSession,
    config: GatewayConfig,
    *,
    background_tasks: BackgroundTasks,
    blocked_addresses: BlockedAddresses,
    invites: SignupInvitePort,
    signup_addresses: SignupAddressPort,
    organizations: OrganizationService,
    submission: SignupSubmission,
    uow: UnitOfWork,
) -> User | None:
    """Claim an identity ``organization_service`` already recorded against an organization, create
    the one an invitation allows, register a new one where the deployment allows it, or do nothing.

    An invitation that allows an account answers ahead of the other three, which depend on
    ``open_signup`` (otari-ai#2100). Off, the
    default and the single-tenant posture, this only ever completes an identity
    an organization still wants, an active member or an invitee with a pending
    invitation, and creates nothing from nothing, because on a deployment with
    one tenant anybody who can reach the dashboard could otherwise join it. On,
    an address no organization wants is registered
    instead, with an organization and workspace of its own
    (``OrganizationService.provision_signup_tenancy``), which is how a control
    plane serving many tenants takes its first member of each.

    A refusal writes nothing and answers like a claim, so it does not reveal which addresses hold an account.
    An address that has a password, an address that is already verified, and a deactivated identity are refused.
    An address that is already verified is mailed a notice that it has an account and how it signs in.
    An unknown address is registered where ``open_signup`` is on, and refused otherwise.
    An identity ``unverified_identity_is_claimable`` refuses is refused too.
    The sign-up address policy is checked before any identity or invitation lookup, including
    for invited addresses. An address the deployment's email blocklist matches is refused too.
    A verified address is refused because a password set on it would sign in with no proof of the mailbox.
    A deactivated identity is refused so that no password or verification token waits on it for a reactivation.
    ``password`` is validated before the lookup, so a policy violation answers the same for every address.
    So is ``terms_accepted``, which is required where the deployment publishes terms.

    Returns the identity that was claimed or registered, or ``None`` on every
    enumeration-safe path, so a caller can tell the two apart without the
    response doing so. That is what lets the route notify ``GrowthSignalPort`` of
    a genuine signup and stay silent otherwise.

    Refuses before writing anything if this deployment cannot mail the
    verification link: a signup that could never be verified would strand the
    caller in the unverified, hard-blocked state #650's sign-in gate enforces.

    ``submission.invite_token`` is the invitation the caller named, and None where they named
    none. Where ``invites`` allows an account for it, the address is recorded as proved by the
    mailbox the link reached, no verification email is sent, and the caller can sign in at once.
    That answer is read in the transaction that writes the account, so the two commit together.
    An invitation registers an address this deployment would otherwise refuse. It decides nothing
    about the organization the account lands in, which is settled as it is for any other signup.

    ``organizations`` must be built on ``uow``, with the listeners a
    registration's membership and workspace need.
    The mail send is scheduled on ``background_tasks`` after the commit rather
    than awaited: an SMTP round trip on the claim branch alone would let a
    caller tell it from the early return by response time. The account is
    durable whether or not the message goes out.
    """
    mailer = Mailer(config)
    # Asked before anything reads the address, so the refusal cannot differ by address.
    mailer.require_can_deliver()
    password = submission.password
    validate_new_password(password)
    if config.terms_url is not None and not submission.terms_accepted:
        raise TermsNotAcceptedError
    full_name = _normalized_full_name(submission.full_name)

    address = validated_email(submission.email)
    if not await signup_addresses.allows_address(address):
        raise DisposableEmailAddressError
    if await blocked_addresses.blocked_among([address]):
        await verify_absent_password_async(password)
        return None
    identity = await UserRepository(db).get_by_email(address)
    if identity is not None and (identity.sign_in_means is not SignInMeans.NONE or not identity.is_active):
        # Pays the same bcrypt cost the claim path pays hashing a fresh
        # password, so the two cases are closer in wall-clock time than a bare
        # early return would be. Not a full equalization (the claim path also
        # commits and mails), but it closes the cheapest, most repeatable part
        # of the gap the way ``authenticate`` already does for a sign-in on an
        # address with no stored hash.
        await verify_absent_password_async(password)
        if identity.is_active and identity.email_verified_at is not None:
            _schedule_account_exists_notice(mailer, identity, background_tasks=background_tasks, to=address)
        return None
    # Hashed above the block, because on SQLite the identity's row lock it takes is the engine's
    # one write lock and the KDF is slow by design. Below the refusals above, so each of those
    # still answers in one KDF, and this is the one every path through the block pays.
    hashed_password = await hash_password_async(password)
    try:
        async with uow:
            invited = submission.invite_token is not None and await invites.allows_an_account(
                submission.invite_token, claimed_address=address
            )
            if identity is None:
                if not invited and not config.open_signup:
                    raise _SignupRefused
                # An invited address is not a stranger, so an invitation registers it where this
                # deployment refuses an open signup.
                registration = await organizations.provision_signup_tenancy(email=address, full_name=full_name)
                if not registration.created:
                    raise _SignupRefused
                account = registration.identity
            else:
                # An identity no organization still wants is treated as a new address would be.
                await organizations.provision_tenancy_for_claim(
                    identity, open_signup=config.open_signup, full_name=full_name
                )
                # The lock comes before the rule below, so nothing can drop the identity between
                # that answer and the write depending on it.
                await organizations.lock_identity(identity.id)
                if not invited and not await unverified_identity_is_claimable(
                    organizations, identity, open_signup=config.open_signup
                ):
                    raise _SignupRefused
                account = identity

            token = generate_token()
            values: dict[str, str | datetime | None] = {"full_name": account.full_name or full_name}
            if invited:
                # The address is recorded as proved by its own mailbox. Only the port's obligation
                # to answer for a delivered link makes that truthful.
                values.update(address_values(AddressAuthority.MAILBOX, now=datetime.now(UTC)))
            else:
                values["email_verification_token_hash"] = hash_token(token)
                values["email_verification_token_expires_at"] = datetime.now(UTC) + timedelta(
                    hours=config.email_verification_expiry_hours
                )
            if submission.terms_accepted:
                values["terms_accepted_at"] = datetime.now(UTC)
            values["signup_ip"] = submission.origin.stored_ip
            values["signup_country"] = submission.origin.country
            # NOTE: A provider sign-in or another first password can commit after the check above.
            # The condition in this write decides.
            claimed = await UserRepository(db).claim_first_password(
                account.id,
                hashed_password=hashed_password,
                require_unverified=True,
                values=values,
            )
            if not claimed:
                raise _SignupRaceLostError
    except _SignupRefused:
        # The hash above was paid for a password this will not store, which is what makes a
        # refusal here take about as long as a claim. Paying a second KDF would make it longer.
        return None
    except _SignupRaceLostError:
        return None
    await db.refresh(account)
    if invited:
        return account

    background_tasks.add_task(
        mailer.send,
        to=address,
        message=render_verification_email(
            verify_link=mailer.link(f"/verify-email#token={token}"),
            expiry_hours=config.email_verification_expiry_hours,
            asset_root=mailer.asset_root,
        ),
    )
    return account


async def verify_email(
    db: AsyncSession,
    *,
    organizations: OrganizationService,
    blocked_addresses: BlockedAddresses,
    token: str,
    password: str,
    open_signup: bool,
) -> User:
    """Confirm an address, lifting the sign-in gate #650 added to ``authenticate``.

    ``password`` must be the one chosen at signup. Anyone can sign up with an
    address they do not hold and choose its password, and the link then goes to
    the address's real owner, who would otherwise verify the stranger's
    password by clicking it. Only someone holding both the mailbox and the
    password verifies, and a mismatch consumes nothing. An owner who did not
    sign up takes the account back with a password reset instead.

    One error for unknown, expired, already-consumed, and deactivated: a token
    that no longer resolves to a row (cleared by a prior use, or never issued),
    one whose expiry has passed, one whose identity has been deactivated
    since it was issued, and one whose identity ``unverified_identity_is_claimable``
    refuses all raise ``VerificationTokenInvalidError``, the same
    collapse ``InvitationNotFoundError`` gives an invitation token for the same
    reason. The deactivation check matches ``resolve_dashboard_session`` and
    ``authenticate``: deactivating someone has to end every road back in, not
    just the one ``authenticate`` itself checks. Single-use is the hash and
    expiry columns going back to ``NULL`` on success: a replayed token then
    matches no row at all.

    A token that would otherwise verify, presented with the wrong password,
    raises ``VerificationPasswordIncorrectError`` instead, so the person knows
    the link still works. Only a holder of the link learns that.

    Locked, then re-resolved, before any write: two concurrent verifications
    of the same token could otherwise both read a live, unexpired hash
    (nothing has committed yet to see) and both proceed, which is harmless
    here (the same identity gets verified twice), but leaves the second racer
    through the lock re-resolving to nothing and correctly raising instead.
    Same pattern as ``organization_service.accept_invitation``.

    Under ``open_signup``, an identity no organization still wants by the time
    it is verified (its invitation revoked or lapsed since signup) gets an
    organization and workspace of its own first, as signup would have given it
    (``OrganizationService.provision_tenancy_for_claim``). ``organizations`` must
    then be built on a Unit of Work.
    """
    users = UserRepository(db)
    identity = await users.get_by_verification_token_hash(hash_token(token))
    if identity is None or identity.email_verification_token_expires_at is None or not identity.is_active:
        raise VerificationTokenInvalidError
    # Before the lock: the check reads through its own block, whose commit would release the lock.
    if identity.email is not None and await blocked_addresses.blocked_among([identity.email]):
        raise VerificationTokenInvalidError
    # Before the proof, so a lapsed token is refused without paying for one. The read under the
    # lock below is the authoritative one, and asks this again.
    if identity.email_verification_token_expires_at < datetime.now(UTC):
        raise VerificationTokenInvalidError
    # Also before the lock, for a different reason: the KDF is slow by design, and on SQLite a row
    # lock is the engine's one write lock, so proving under it would hold every other writer in the
    # deployment off for the proof's duration. The answer is held to its place below, so the order a
    # caller learns refusals in does not change, and the hash it was proved against is held to again
    # under the lock, so a password replaced in between is refused.
    #
    # NOTE: A token that reaches this line pays for the proof even where a check below refuses it,
    # so a refusal that can be decided from the row alone belongs above this line.
    proved_hash = identity.hashed_password
    proved = proved_hash is not None and await verify_password_async(password, proved_hash)
    await users.lock(identity.id)
    identity = await users.get_by_verification_token_hash(hash_token(token))
    if identity is None or identity.email_verification_token_expires_at is None or not identity.is_active:
        raise VerificationTokenInvalidError
    if identity.email_verification_token_expires_at < datetime.now(UTC):
        raise VerificationTokenInvalidError
    if not await unverified_identity_is_claimable(organizations, identity, open_signup=open_signup):
        raise VerificationTokenInvalidError
    if not proved or identity.hashed_password != proved_hash:
        raise VerificationPasswordIncorrectError
    if await organizations.provision_tenancy_for_claim(identity, open_signup=open_signup, full_name=None):
        # That block committed, which released the lock, so the token is resolved again under a new one.
        await users.lock(identity.id)
        identity = await users.get_by_verification_token_hash(hash_token(token))
        if (
            identity is None
            or not identity.is_active
            or identity.email_verification_token_expires_at is None
            or identity.email_verification_token_expires_at < datetime.now(UTC)
        ):
            raise VerificationTokenInvalidError

    record_address(identity, now=datetime.now(UTC), authority=AddressAuthority.MAILBOX)
    identity.email_verification_token_hash = None
    identity.email_verification_token_expires_at = None
    db.add(identity)
    await db.commit()
    return identity


async def resend_verification_email(
    db: AsyncSession,
    config: GatewayConfig,
    *,
    organizations: OrganizationService,
    blocked_addresses: BlockedAddresses,
    background_tasks: BackgroundTasks,
    email: str,
) -> None:
    """Mail a fresh verification link, or do nothing: the caller cannot tell which.

    Enumeration-safe by construction rather than by a caller-side generic
    response: an unknown address, one with no password yet (never claimed),
    one already verified, one whose identity has been deactivated, and one
    ``unverified_identity_is_claimable`` refuses all return with nothing sent,
    and only the genuinely-unverified case mints a token and mails it. A fresh
    token replaces any prior one outright, so an old, unopened link stops
    working the moment a new one is requested.

    The early return still pays a bcrypt-equivalent cost first
    (``verify_absent_password_async``), the same reason ``authenticate`` pays
    one for an address with no stored hash: without it, the ineligible path
    returns after one SELECT while the eligible one goes on to a commit, and
    that gap is measurable enough to narrow down which case a given address
    fell into. The mail send is scheduled on ``background_tasks`` for the same
    reason: awaiting it would reopen that gap.
    """
    mailer = Mailer(config)
    mailer.require_can_deliver()

    address = validated_email(email)
    identity = (
        None if await blocked_addresses.blocked_among([address]) else await UserRepository(db).get_by_email(address)
    )
    if (
        identity is None
        or identity.sign_in_means is not SignInMeans.UNVERIFIED_PASSWORD
        or not identity.is_active
        or not await unverified_identity_is_claimable(organizations, identity, open_signup=config.open_signup)
    ):
        await verify_absent_password_async(_TIMING_EQUALIZER)
        return

    token = generate_token()
    identity.email_verification_token_hash = hash_token(token)
    identity.email_verification_token_expires_at = datetime.now(UTC) + timedelta(
        hours=config.email_verification_expiry_hours
    )
    db.add(identity)
    await db.commit()

    background_tasks.add_task(
        mailer.send,
        to=address,
        message=render_verification_email(
            verify_link=mailer.link(f"/verify-email#token={token}"),
            expiry_hours=config.email_verification_expiry_hours,
            asset_root=mailer.asset_root,
        ),
    )


async def request_password_reset(
    db: AsyncSession,
    config: GatewayConfig,
    *,
    organizations: OrganizationService,
    blocked_addresses: BlockedAddresses,
    sso_enforcement: SsoEnforcement,
    background_tasks: BackgroundTasks,
    email: str,
) -> None:
    """Mail a password-reset link, or do nothing: the caller cannot tell which.

    Enumeration-safe the same way ``resend_verification_email`` is, including
    paying the same timing-equalizing cost on the early return, backgrounding
    the mail send the same way, and refusing a deactivated identity for the
    same reason. Works on an unverified identity too, deliberately: forgetting
    a password predates ever verifying it, so gating this on
    ``email_verified_at`` would strand exactly the caller it exists to help.

    Works on an identity an organization still wants and nobody has claimed (no
    password, unverified), since the link proves the mailbox and "forgot my
    password" is what that person tries. Completing it verifies the address.
    An unverified identity is held to ``unverified_identity_is_claimable``. A verified
    identity with no password signs in with a provider, which is the one way in it
    has, so it gets no link; it is mailed a notice saying how it signs in instead.
    An identity some organization's own SSO enforcement refuses gets the same silent
    no-op, rather than a refusal that would confirm which address that is.
    """
    mailer = Mailer(config)
    mailer.require_can_deliver()

    address = validated_email(email)
    identity = (
        None if await blocked_addresses.blocked_among([address]) else await UserRepository(db).get_by_email(address)
    )
    if identity is not None and identity.is_active and identity.sign_in_means is SignInMeans.WITHOUT_PASSWORD:
        await verify_absent_password_async(_TIMING_EQUALIZER)
        _schedule_account_exists_notice(mailer, identity, background_tasks=background_tasks, to=address)
        return
    if (
        identity is None
        or not identity.is_active
        or not await unverified_identity_is_claimable(organizations, identity, open_signup=config.open_signup)
        or await sso_enforcement.refuses_every_membership(user=identity)
    ):
        await verify_absent_password_async(_TIMING_EQUALIZER)
        return

    token = generate_token()
    identity.password_reset_token_hash = hash_token(token)
    identity.password_reset_token_expires_at = datetime.now(UTC) + timedelta(hours=config.password_reset_expiry_hours)
    db.add(identity)
    await db.commit()

    background_tasks.add_task(
        mailer.send,
        to=address,
        message=render_password_reset_email(
            reset_link=mailer.link(f"/reset-password#token={token}"),
            expiry_hours=config.password_reset_expiry_hours,
            asset_root=mailer.asset_root,
        ),
    )


async def reset_password(
    db: AsyncSession,
    config: GatewayConfig,
    *,
    organizations: OrganizationService,
    blocked_addresses: BlockedAddresses,
    sso_enforcement: SsoEnforcement,
    token: str,
    new_password: str,
    terms_accepted: bool = False,
    origin: SignupOrigin | None = None,
) -> User | None:
    """Complete a password reset. Single-use, the same way ``verify_email`` is.

    Returns the identity when this reset is the first way in it has ever had
    (no password, unverified), which the caller reports as a signup, and
    ``None`` for an ordinary reset.

    A reset on an unverified identity is a claim, so it is held to
    ``unverified_identity_is_claimable`` when it completes, not only when the
    link was mailed. Under ``open_signup``, a reset that proves an unproved
    address of an identity no organization still wants gives it an
    organization and workspace of its own, as signup and a provider sign-in do.
    A reset that takes over an unverified address also drops the name whoever
    signed up chose, and renames the organization that signup founded. Both are
    committed before the identity is changed, so ``organizations`` must be built
    on a Unit of Work. A shared token does neither, since it proves nothing.

    Where the deployment publishes terms and the identity has accepted none,
    ``terms_accepted`` is required, because the reset may be what makes the
    account usable at all. A reset that records that acceptance also records
    ``origin`` on an account that holds none.

    The mailbox proof replaces an unproved address, so the
    passkeys registered before it go as well as the sessions
    (``forget_unproven_access``).

    A shared token (``is_shared_token``) reached the person through an operator rather than the mailbox, so it
    proves nothing about the address: completing it leaves ``email_proven_at`` null, the way a password
    chosen through an invitation link does. A later provider sign-in or emailed reset then proves it.

    No current password to prove, unlike ``update_password``: that is the
    entire point of a reset. Every other session this identity holds is
    revoked, the same as an ordinary password change, so a session opened
    before the account was recovered does not outlive the reset that took it
    back. A deactivated identity's token is refused the same way an unknown or
    expired one is, matching ``verify_email``: deactivation has to end every
    road back in, not just the one ``authenticate`` itself checks.

    Locked, then re-resolved, before any write: two concurrent resets of the
    same token could otherwise both read a live, unexpired hash (nothing has
    committed yet to see) and both proceed, each setting a different password
    and each receiving success, with the last write winning. The second racer
    through the lock re-resolves to nothing and raises instead. Same pattern
    as ``organization_service.accept_invitation`` and ``verify_email`` above.

    Where ``open_signup`` is off, an unverified identity is held to signup's
    rule again here, because an organization can drop it after the link was mailed.
    A link mailed before its address was blocked is refused as invalid, and so
    is one whose identity some organization's own SSO enforcement now refuses.
    """
    users = UserRepository(db)
    # Before the lock: the check reads through its own block, whose commit would release the lock.
    pending = await users.get_by_reset_token_hash(hash_token(token))
    if pending is None:
        raise ResetTokenInvalidError
    if pending.email is not None and await blocked_addresses.blocked_among([pending.email]):
        raise ResetTokenInvalidError
    if await sso_enforcement.refuses_every_membership(user=pending):
        raise ResetTokenInvalidError
    validate_new_password(new_password)
    # Hashed before the lock, because it is slow by design and on SQLite the identity's row lock is
    # the engine's one write lock. Below the refusals above, so a token nobody minted costs none.
    hashed_password = await hash_password_async(new_password)
    identity = await _locked_reset_identity(users, organizations, token=token, open_signup=config.open_signup)
    needs_terms = identity.terms_accepted_at is None and config.terms_url is not None
    if needs_terms and not terms_accepted:
        raise TermsNotAcceptedError
    # A shared link proves nothing about the address, so it claims nothing either.
    if not is_shared_token(token) and await organizations.provision_tenancy_for_claim(
        identity, open_signup=config.open_signup, full_name=None, replaces_unproven=True
    ):
        # That block committed, which released the lock, so the token is resolved and checked again under a new one.
        identity = await _locked_reset_identity(users, organizations, token=token, open_signup=config.open_signup)
    now = datetime.now(UTC)
    if needs_terms:
        identity.terms_accepted_at = now
        if origin is not None and identity.signup_ip is None and identity.signup_country is None:
            identity.signup_ip = origin.stored_ip
            identity.signup_country = origin.country

    first_claim = identity.sign_in_means is SignInMeans.NONE
    if identity.email_proven_at is None:
        await forget_unproven_access(db, identity.id)
    else:
        await revoke_user_dashboard_sessions(db, identity.id)
    identity.hashed_password = hashed_password
    identity.password_reset_token_hash = None
    identity.password_reset_token_expires_at = None
    unverified = identity.email_verified_at is None
    record_address(
        identity,
        now=now,
        authority=AddressAuthority.ORGANIZATION if is_shared_token(token) else AddressAuthority.MAILBOX,
    )
    if unverified:
        identity.email_verification_token_hash = None
        identity.email_verification_token_expires_at = None
    db.add(identity)
    await db.commit()
    return identity if first_claim else None


def _schedule_account_exists_notice(
    mailer: Mailer, identity: User, *, background_tasks: BackgroundTasks, to: str
) -> None:
    """Mail ``to`` that it already has an account and how it signs in, after the response is sent."""
    background_tasks.add_task(
        mailer.send,
        to=to,
        message=render_account_exists_email(
            sign_in_link=mailer.link("/"),
            has_password=identity.hashed_password is not None,
            provider=provider_label(identity.oauth_provider) if identity.oauth_provider else None,
            asset_root=mailer.asset_root,
        ),
    )


async def _locked_reset_identity(
    users: UserRepository, organizations: OrganizationService, *, token: str, open_signup: bool
) -> User:
    """Lock the identity a reset token names and return it, while the token can still be redeemed.

    Resolved again under the lock, so a concurrent reset that spent the token is
    seen, and then held to every condition a redemption needs: the identity is
    active, the token has not expired, and an unverified identity is still
    claimable. Anything else raises ``ResetTokenInvalidError``.
    """
    identity = await users.get_by_reset_token_hash(hash_token(token))
    if identity is None:
        raise ResetTokenInvalidError
    await users.lock(identity.id)
    identity = await users.get_by_reset_token_hash(hash_token(token), populate_existing=True)
    if (
        identity is None
        or not identity.is_active
        or identity.password_reset_token_expires_at is None
        or identity.password_reset_token_expires_at < datetime.now(UTC)
        or not await unverified_identity_is_claimable(organizations, identity, open_signup=open_signup)
    ):
        raise ResetTokenInvalidError
    return identity


async def operator_has_password(db: AsyncSession) -> bool:
    """Whether the bootstrap operator can sign in with a password.

    This is what "the deployment has been claimed" means, and it is the switch
    between the two sign-in credentials: while it is False the master key is
    still accepted as a dashboard login, and once it is True that login is
    retired and the master key is an API credential only (otari-ai#1716). Read
    off the identity rather than a settings row recording the claim, so it
    cannot disagree with whether that password sign-in could actually succeed.

    Scoped to the one identity the master key resolves to, and not to "does any
    row hold a password" (#702). The two answer the same on a deployment whose
    only writer of ``hashed_password`` is the operator claiming it, and come
    apart in both directions once anything else writes that column:

    - A member who completes signup or a reset would otherwise retire an
      operator's dashboard login by an act of their own, on a deployment the
      operator never claimed, with no UI path back in (the way back is the
      master key against ``PUT /v1/auth/password``).
    - Identities arriving from the platform carry a password already
      (otari-ai#1644's backfill), so a re-parented deployment would otherwise
      read as claimed on first boot and ask the operator, at the sign-in
      screen, for credentials they do not have.

    No marked identity is not claimed: first boot has not run, so the master
    key is the only credential there is.
    """
    operator = await load_bootstrap_identity(db)
    return operator is not None and operator.hashed_password is not None


async def password_sign_in_possible(db: AsyncSession) -> bool:
    """Whether the email and password form could sign anybody in right now.

    The companion to ``operator_has_password``, and deliberately the broad
    question that one refuses to answer: any active identity holding a password,
    not the operator's alone. The two are asked by the bootstrap for different
    purposes, which is why both exist. ``operator_has_password`` decides whether
    the *master key* is still a dashboard login, a question only the operator's
    row can settle. This decides whether the *password* form is worth showing,
    and every row can settle that, because ``authenticate`` has never cared
    which identity it is verifying (otari-ai#2100).

    False on a fresh deployment, where the form would be a box with no possible
    answer, and the master-key branch of the sign-in screen is the only one.
    """
    return await UserRepository(db).any_active_with_password()


def _is_email_conflict(exc: IntegrityError) -> bool:
    """Whether this integrity error is the unique index on ``user.email``.

    Matched on the constraint the engine names rather than on "an IntegrityError
    happened", so a different violation keeps its own error instead of being
    reported as a taken address.

    Both engines are recognized from the message today: PostgreSQL names the
    index in it (``ix_user_email``) and SQLite names the column
    (``UNIQUE constraint failed: user.email``). The ``constraint_name`` check
    ahead of it is belt and braces rather than the PostgreSQL path: SQLAlchemy's
    asyncpg wrapper does not carry that attribute, so it never fires on this
    stack, and it is kept because a driver that does expose it (psycopg, which
    ``TEST_DATABASE_URL`` may name) is then matched structurally instead of by
    text.
    """
    orig = exc.orig
    constraint = getattr(orig, "constraint_name", None)
    if constraint == _EMAIL_UNIQUE_INDEX:
        return True
    detail = str(orig).lower()
    return _EMAIL_UNIQUE_INDEX in detail or "user.email" in detail


async def _claimable_email(db: AsyncSession, identity: User, email: str) -> str:
    """Normalize an address and refuse one another identity already holds.

    Checked here rather than left to the unique index, which is case-sensitive
    on both engines: two rows differing only in case would both insert and then
    ``get_by_email``, which matches case-insensitively, would have to pick one.
    """
    candidate = validated_email(email)
    holder = await UserRepository(db).get_by_email(candidate)
    if holder is not None and holder.id != identity.id:
        raise EmailAlreadyInUseError(candidate)
    return candidate


__all__ = [
    "SignupSubmission",
    "authenticate",
    "create_user_for_signup",
    "describe_caller",
    "forget_unproven_access",
    "operator_has_password",
    "password_sign_in_possible",
    "request_password_reset",
    "resend_verification_email",
    "report_new_account",
    "report_sign_in",
    "reset_password",
    "set_password",
    "unverified_identity_is_claimable",
    "update_avatar_face",
    "update_full_name",
    "update_password",
    "verify_email",
]
