"""The master key stays the deployment API credential; verification and reset tokens are opaque,
hashed at rest and cleared on use.
"""

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from fastapi import BackgroundTasks
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.address_proof import address_values, mark_address_usable, record_address
from gateway.core.addresses import stored_address
from gateway.core.config import GatewayConfig
from gateway.core.tokens import generate_token, hash_token, is_shared_token
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.identity_exceptions import (
    AccountRecoveredMeanwhileError,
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
from gateway.models.api_keys import APIKey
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
from gateway.types.client_origin import ClientOrigin

_EMAIL_UNIQUE_INDEX = "ix_user_email"

# Never checked against anything; only its length and the fixed bcrypt cost matter.
_TIMING_EQUALIZER = "otari:no-op-verification"  # pragma: allowlist secret


async def _equalize_timing(db: AsyncSession) -> None:
    """Pay the derivation cost of the path not taken, with no transaction of this call still open.

    NOTE: deciding eligibility takes row locks, and a derivation under one holds them for its own
    duration. The caller must have written nothing it still needs.
    """
    await db.rollback()
    await verify_absent_password_async(_TIMING_EQUALIZER)


async def authenticate(db: AsyncSession, *, email: str, password: str) -> User:
    """Every failure up to a wrong password raises the same ``InvalidCredentialsError`` and pays for
    a verification, hiding which accounts exist.
    """
    users = UserRepository(db)
    identity = await users.get_by_email(email)
    # The text as typed goes first, so a row stored before domains were punycoded still signs in.
    if identity is None and (address := stored_address(email)) not in (None, email.strip().lower()):
        identity = await users.get_by_email(address)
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
    """The account is re-read before the proof, or a password an operator since replaced would pass
    and the write would undo the replacement.
    """
    await db.refresh(identity)
    if identity.hashed_password is None:
        raise PasswordNotSetError
    if not await verify_password_async(current_password, identity.hashed_password):
        raise CurrentPasswordIncorrectError
    if current_password == new_password:
        raise UnmodifiedPasswordError
    # Records no address: proving a password says the caller owns the account, not that they receive
    # mail at the address, so a change must not inherit a proof it never earned.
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
    """Callers state ``authority`` from what they proved; only a mailbox proof sets
    ``email_proven_at``, and other sessions and pending tokens are revoked.
    """
    validate_new_password(new_password)
    if await sso_enforcement.refuses_every_membership(user=identity):
        raise PasswordLinkUnavailableError(
            "Every organization this account belongs to requires sign-in through its own connection."
        )
    # Hashed before the lock because it is slow by design.
    hashed_password = await hash_password_async(new_password)
    # Taken after the check above, whose block commits and would release it; re-read under lock so a
    # concurrent provider sign-in cannot move the proof date.
    users = UserRepository(db)
    await users.lock(identity.id)
    await db.refresh(identity)
    # The check above commits, dropping every row lock, so the proof is asked again here where
    # nothing commits before the write.
    if proved_hash is not None and identity.hashed_password != proved_hash:
        raise CurrentPasswordIncorrectError
    if identity.hashed_password is None and not await users.lock_for_a_first_password(identity.id):
        await db.refresh(identity)
        if identity.oauth_provider is not None:
            raise FirstPasswordNotAcceptedError(provider_label(identity.oauth_provider))
        # A password landed between the read and the hold, so this is no longer a first password and
        # the one now on the account must be proved.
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
    # The write and the revocation are inside the try together: the revocation's DELETE autoflushes
    # the UPDATE, so a duplicate address raises there rather than at the commit.
    try:
        db.add(identity)
        await revoke_user_dashboard_sessions(db, identity.id, keep_token_hash=keep_session_token_hash)
        await db.commit()
    except IntegrityError as exc:
        # ``_claimable_email`` is a preflight, not a lock: two claims can both pass it and the
        # unique index decides, and the loser reports the conflict rather than a 500.
        await db.rollback()
        if email is not None and _is_email_conflict(exc):
            raise EmailAlreadyInUseError(validated_email(email)) from None
        # Any other constraint is a bug, not a race; reporting it as "that address is taken" would
        # send someone chasing the wrong thing.
        raise
    await db.refresh(identity)


async def update_full_name(db: AsyncSession, identity: User, *, full_name: str | None) -> User:
    """Whitespace is collapsed and an empty value becomes NULL, the state an invited member starts
    in; readers fall back to the address.
    """
    identity.full_name = _normalized_full_name(full_name)
    db.add(identity)
    await db.commit()
    await db.refresh(identity)
    return identity


async def update_avatar_face(db: AsyncSession, identity: User, *, face: int | None) -> User:
    identity.avatar_face = face
    db.add(identity)
    await db.commit()
    await db.refresh(identity)
    return identity


async def update_ip_consent(db: AsyncSession, identity: User, *, consent: bool, origin: ClientOrigin) -> User:
    """Record an identity's consent to storing ``origin``'s address, or withdraw it and erase the address, and commit.

    Consenting again replaces the address stored before with this request's.

    Raises:
        AccountRecoveredMeanwhileError: the mailbox was proven since ``identity`` was read, which ended
            the session this request came with, so it may not be the person who holds the account now.
    """
    users = UserRepository(db)
    proven_at = identity.email_proven_at
    await users.lock(identity.id)
    fresh = await users.get_fresh(identity.id)
    if fresh is None or fresh.email_proven_at != proven_at:
        await db.rollback()
        raise AccountRecoveredMeanwhileError
    if consent:
        await users.write_ip_consent(identity.id, at=datetime.now(UTC), ip=origin.stored_ip, country=origin.country)
    else:
        await users.write_ip_consent(identity.id, at=None, ip=None, country=None)
    await db.commit()
    await db.refresh(identity)
    return identity


async def providers_closed_for_ip_consent(
    db: AsyncSession,
    config: GatewayConfig,
    *,
    api_key: APIKey | None,
    session_user_id: str | None,
    accepted_work: bool = False,
) -> frozenset[str]:
    """The provider types ``ip_consent_providers`` closes to a request: empty unless it speaks for a person who
    has not agreed.

    A person's own key and dashboard session bill to their identity's id, so that id names the person. Nothing
    is closed to the master key, which names nobody, nor to a service key, which bills its end users rather
    than its owner, nor to a key that bills to an id that is no identity, such as a name an operator chose.
    ``accepted_work`` is a call on work a provider already accepted, such as a batch's status, results or
    cancellation, which withdrawing consent must not strand, so nothing is closed to it either. Read only
    where the list names a provider.
    """
    listed = frozenset(config.ip_consent_providers)
    if not listed or accepted_work or (api_key is not None and api_key.is_service_key):
        return frozenset()
    spend_user_id = api_key.user_id if api_key is not None else session_user_id
    if spend_user_id is None:
        return frozenset()
    try:
        identity_id = uuid.UUID(spend_user_id)
    except ValueError:
        return frozenset()
    person = await UserRepository(db).get(identity_id)
    if person is None or person.ip_consented_at is not None:
        return frozenset()
    return listed


async def describe_caller(db: AsyncSession, identity: User) -> CallerIdentityPublic:
    return CallerIdentityPublic.of(identity, claims_deployment=await password_claims_deployment(db, identity))


def _normalized_full_name(full_name: str | None) -> str | None:
    return (" ".join(full_name.split()) or None) if full_name else None


async def unverified_identity_is_claimable(
    organizations: OrganizationService, identity: User, *, open_signup: bool
) -> bool:
    """Where signup is closed, an unverified identity is claimable only while an organization still
    wants it, as an active member or as an invitee. Asked at the moment it would let someone in, so
    a link minted while the identity was wanted stops working once it is not.
    """
    if open_signup or identity.email_verified_at is not None:
        return True
    return await organizations.is_still_wanted(identity)


async def forget_unproven_access(db: AsyncSession, user_id: uuid.UUID) -> None:
    """For a mailbox proof replacing an address unverified or verified on an organization's word
    alone; the earlier password's chooser, or whoever gave the IP consent, may lack the mailbox.
    """
    await revoke_user_dashboard_sessions(db, user_id)
    await WebAuthnCredentialRepository(db).delete_for_user(user_id)
    await UserRepository(db).write_ip_consent(user_id, at=None, ip=None, country=None)


async def report_new_account(
    growth: GrowthSignalPort,
    identity: User | None,
    *,
    background_tasks: BackgroundTasks,
    new_account: bool = True,
) -> None:
    """Every claim path answers ``None`` on its enumeration-safe refusals, so only a genuine claim
    notifies; the signal goes to the operator's vendor, not the caller.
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
    """Nothing for an identity with no address, the bootstrap operator's normal state: the address
    is what a vendor keys a person on.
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
    email: str
    password: str
    full_name: str | None = None
    invite_token: str | None = None
    terms_accepted: bool = False
    ip_consent: bool = False
    origin: ClientOrigin = ClientOrigin()


class _SignupRefused(Exception): ...


class _SignupRaceLostError(Exception): ...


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
    """Every refusal writes nothing and returns ``None`` so no account is revealed; mail is
    backgrounded after commit so timing does not leak the branch.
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
        # Pays the bcrypt cost the claim path pays, narrowing the timing gap between a new and an
        # existing address as ``authenticate`` does.
        await verify_absent_password_async(password)
        if identity.is_active and identity.email_verified_at is not None:
            _schedule_account_exists_notice(mailer, identity, background_tasks=background_tasks, to=address)
        return None
    # Hashed above the block because on SQLite a row lock is the engine's one write lock and the KDF
    # is slow.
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
                await organizations.provision_tenancy_for_claim(
                    identity, open_signup=config.open_signup, full_name=full_name
                )
                # The lock comes before the rule below so nothing can drop the identity between that
                # answer and the write depending on it.
                await organizations.lock_identity(identity.id)
                if not invited and not await unverified_identity_is_claimable(
                    organizations, identity, open_signup=config.open_signup
                ):
                    raise _SignupRefused
                account = identity

            token = generate_token()
            values: dict[str, str | datetime | None] = {"full_name": account.full_name or full_name}
            if invited:
                # The address is recorded as proved by its own mailbox, which is truthful only
                # because the port is obliged to answer for a delivered link.
                values.update(address_values(AddressAuthority.MAILBOX, now=datetime.now(UTC)))
            else:
                values["email_verification_token_hash"] = hash_token(token)
                values["email_verification_token_expires_at"] = datetime.now(UTC) + timedelta(
                    hours=config.email_verification_expiry_hours
                )
            if submission.terms_accepted:
                values["terms_accepted_at"] = datetime.now(UTC)
            if submission.ip_consent:
                values.update(submission.origin.consent_values(datetime.now(UTC)))
            # A provider sign-in or another first password can commit after the check above; the
            # condition in this write decides.
            claimed = await UserRepository(db).claim_first_password(
                account.id,
                hashed_password=hashed_password,
                require_unverified=True,
                values=values,
            )
            if not claimed:
                raise _SignupRaceLostError
    except _SignupRefused:
        # The hash above was paid for a password this will not store, so a refusal here takes about
        # as long as a claim; a second KDF would make it longer.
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
    """``password`` must be the one chosen at signup, since anyone can sign up with an address they
    do not hold; locked then re-resolved.
    """
    users = UserRepository(db)
    identity = await users.get_by_verification_token_hash(hash_token(token))
    if identity is None or identity.email_verification_token_expires_at is None or not identity.is_active:
        raise VerificationTokenInvalidError
    # Before the lock: the check reads through its own block, whose commit would release the lock.
    if identity.email is not None and await blocked_addresses.blocked_among([identity.email]):
        raise VerificationTokenInvalidError
    # Before the proof so a lapsed token is refused without paying for one; the read under the lock
    # below is the authoritative one.
    if identity.email_verification_token_expires_at < datetime.now(UTC):
        raise VerificationTokenInvalidError
    # The KDF runs before the lock for the same reason; the proved hash is rechecked under the lock
    # so a replaced password is refused.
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
        # That block committed, which released the lock, so the token is resolved again under a new
        # one.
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
    """Enumeration-safe: the early return pays a bcrypt-equivalent cost and mail is backgrounded, or
    timing would reveal the case.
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
        await _equalize_timing(db)
        return

    token = generate_token()
    identity.email_verification_token_hash = hash_token(token)
    identity.email_verification_token_expires_at = datetime.now(UTC) + timedelta(
        hours=config.email_verification_expiry_hours
    )
    db.add(identity)
    await db.commit()
    await _equalize_timing(db)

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
    """Enumeration-safe like ``resend_verification_email``; an identity an organization's SSO
    refuses gets the same silent no-op.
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
        await _equalize_timing(db)
        return

    token = generate_token()
    identity.password_reset_token_hash = hash_token(token)
    identity.password_reset_token_expires_at = datetime.now(UTC) + timedelta(hours=config.password_reset_expiry_hours)
    db.add(identity)
    await db.commit()
    await _equalize_timing(db)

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
    ip_consent: bool = False,
    origin: ClientOrigin | None = None,
) -> User | None:
    """A shared token reaches the person via an operator, proving nothing: ``email_proven_at`` stays
    null; locked then re-resolved against concurrent resets.
    ``ip_consent`` stores consent to ``origin``'s address; a mailbox proof first erases an earlier one.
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
    # Hashed before the lock because it is slow and on SQLite the identity's row lock is the
    # engine's one write lock; below the refusals so a token nobody minted costs none.
    hashed_password = await hash_password_async(new_password)
    identity = await _locked_reset_identity(users, organizations, token=token, open_signup=config.open_signup)
    needs_terms = identity.terms_accepted_at is None and config.terms_url is not None
    if needs_terms and not terms_accepted:
        raise TermsNotAcceptedError
    # A shared link proves nothing about the address, so it claims nothing either.
    if not is_shared_token(token) and await organizations.provision_tenancy_for_claim(
        identity, open_signup=config.open_signup, full_name=None, replaces_unproven=True
    ):
        # That block committed, which released the lock, so the token is resolved and checked again
        # under a new one.
        identity = await _locked_reset_identity(users, organizations, token=token, open_signup=config.open_signup)
    now = datetime.now(UTC)
    if needs_terms:
        identity.terms_accepted_at = now

    first_claim = identity.sign_in_means is SignInMeans.NONE
    if identity.email_proven_at is None:
        await forget_unproven_access(db, identity.id)
    else:
        await revoke_user_dashboard_sessions(db, identity.id)
    # After the line above, which erases a consent given before the mailbox was proven.
    if ip_consent and origin is not None:
        await users.write_ip_consent(identity.id, at=now, ip=origin.stored_ip, country=origin.country)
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
    """Resolved again under the lock so a concurrent reset that spent the token is seen; anything
    else raises ``ResetTokenInvalidError``.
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
    """Scoped to the one identity the master key resolves to, not any row holding a password; no
    marked identity is not claimed.
    """
    operator = await load_bootstrap_identity(db)
    return operator is not None and operator.hashed_password is not None


async def password_sign_in_possible(db: AsyncSession) -> bool:
    """Asks whether any active identity holds a password, unlike ``operator_has_password``; false on
    a fresh deployment.
    """
    return await UserRepository(db).any_active_with_password()


def _is_email_conflict(exc: IntegrityError) -> bool:
    """Matched on the named constraint; PostgreSQL names the index in the message and SQLite the
    column, and ``constraint_name`` only fires for psycopg.
    """
    orig = exc.orig
    constraint = getattr(orig, "constraint_name", None)
    if constraint == _EMAIL_UNIQUE_INDEX:
        return True
    detail = str(orig).lower()
    return _EMAIL_UNIQUE_INDEX in detail or "user.email" in detail


async def _claimable_email(db: AsyncSession, identity: User, email: str) -> str:
    """Checked here because the unique index is case-sensitive on both engines: rows differing only
    in case would both insert, and ``get_by_email`` matches case-insensitively.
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
    "providers_closed_for_ip_consent",
    "request_password_reset",
    "resend_verification_email",
    "report_new_account",
    "report_sign_in",
    "reset_password",
    "set_password",
    "unverified_identity_is_claimable",
    "update_avatar_face",
    "update_full_name",
    "update_ip_consent",
    "update_password",
    "verify_email",
]
