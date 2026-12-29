"""Sign-in is usernameless (no ``allowCredentials``), registration requires a discoverable
credential, and a passkey never bootstraps an identity.
"""

import json
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col
from webauthn import (
    generate_authentication_options,
    generate_registration_options,
    options_to_json,
    verify_authentication_response,
    verify_registration_response,
)
from webauthn.helpers import base64url_to_bytes, bytes_to_base64url, parse_client_data_json
from webauthn.helpers.exceptions import (
    InvalidAuthenticationResponse,
    InvalidJSONStructure,
    InvalidRegistrationResponse,
)
from webauthn.helpers.structs import (
    AuthenticatorSelectionCriteria,
    PublicKeyCredentialDescriptor,
    ResidentKeyRequirement,
    UserVerificationRequirement,
)

from gateway.core.config import GatewayConfig, RelyingParty
from gateway.exceptions.identity_exceptions import (
    PasskeyAlreadyRegisteredError,
    PasskeyCeremonyError,
    PasskeyLimitReachedError,
    PasskeyNameTakenError,
    PasskeyNotFoundError,
    PasskeySignInFailedError,
    PasskeysNotConfiguredError,
)
from gateway.log_config import logger
from gateway.models.tenancy import (
    WEBAUTHN_CHALLENGE_TTL_SECONDS,
    User,
    WebAuthnChallenge,
    WebAuthnCredential,
    WebAuthnCredentialPublic,
)

# Counted over every row the identity holds, not per relying-party ID, so a changed ID cannot grant
# another twenty.
MAX_PASSKEYS_PER_IDENTITY = 20

# Not derived from the user agent: every passkey registered from the same browser would get the same
# string.
DEFAULT_PASSKEY_NAME = "Passkey"


def require_relying_party(config: GatewayConfig) -> RelyingParty:
    relying_party = config.webauthn_relying_party
    if relying_party is None:
        raise PasskeysNotConfiguredError
    return relying_party


async def _issue_challenge(db: AsyncSession, challenge: bytes, *, ceremony: str, user_id: uuid.UUID | None) -> None:
    """Expired rows are swept here, once per ceremony, so the sweep never runs on a read path. The
    caller commits.
    """
    now = datetime.now(UTC)
    await db.execute(delete(WebAuthnChallenge).where(col(WebAuthnChallenge.expires_at) < now))
    db.add(
        WebAuthnChallenge(
            challenge=bytes_to_base64url(challenge),
            ceremony=ceremony,
            user_id=user_id,
            expires_at=now + timedelta(seconds=WEBAUTHN_CHALLENGE_TTL_SECONDS),
        )
    )


async def _spend_challenge(db: AsyncSession, challenge: bytes, *, ceremony: str) -> uuid.UUID | None:
    """One conditional DELETE, not SELECT then delete, since single use is the security property and
    two requests could replay one assertion.
    """
    encoded = bytes_to_base64url(challenge)
    row = (
        await db.execute(
            delete(WebAuthnChallenge)
            .where(col(WebAuthnChallenge.challenge) == encoded)
            .returning(
                col(WebAuthnChallenge.ceremony),
                col(WebAuthnChallenge.user_id),
                col(WebAuthnChallenge.expires_at),
            )
        )
    ).first()
    if row is None:
        raise PasskeyCeremonyError
    spent_ceremony: str = row[0]
    issued_to: uuid.UUID | None = row[1]
    expires_at: datetime = row[2]
    if spent_ceremony != ceremony:
        raise PasskeyCeremonyError
    # SQLite hands the timestamp back naive.
    if (expires_at if expires_at.tzinfo is not None else expires_at.replace(tzinfo=UTC)) < datetime.now(UTC):
        raise PasskeyCeremonyError
    return issued_to


def _challenge_of(response: dict[str, Any]) -> bytes:
    """Read off clientDataJSON only as the lookup key and passed as ``expected_challenge``;
    authenticity comes from matching a row this server issued and from the signature.
    """
    try:
        client_data = base64url_to_bytes(response["response"]["clientDataJSON"])
    except (KeyError, TypeError, ValueError) as exc:
        raise PasskeyCeremonyError from exc
    try:
        return parse_client_data_json(client_data).challenge
    except (InvalidJSONStructure, ValueError) as exc:
        raise PasskeyCeremonyError from exc


async def _credentials_for(db: AsyncSession, user_id: uuid.UUID, rp_id: str) -> list[WebAuthnCredential]:
    """Filtered by ``rp_id`` because a row under a previous ID cannot be asserted now; not for
    names, use ``_all_credentials_for``.
    """
    result = await db.execute(
        select(WebAuthnCredential)
        .where(col(WebAuthnCredential.user_id) == user_id, col(WebAuthnCredential.rp_id) == rp_id)
        .order_by(col(WebAuthnCredential.created_at))
    )
    return list(result.scalars().all())


async def _all_credentials_for(db: AsyncSession, user_id: uuid.UUID) -> list[WebAuthnCredential]:
    """Names are unique per ``(user_id, name)`` without ``rp_id``, so the rp-filtered list would hit
    an ``IntegrityError`` reported as already registered.
    """
    result = await db.execute(
        select(WebAuthnCredential)
        .where(col(WebAuthnCredential.user_id) == user_id)
        .order_by(col(WebAuthnCredential.created_at))
    )
    return list(result.scalars().all())


async def _refuse_at_the_ceiling(db: AsyncSession, user_id: uuid.UUID) -> None:
    held = (
        await db.execute(
            select(func.count()).select_from(WebAuthnCredential).where(col(WebAuthnCredential.user_id) == user_id)
        )
    ).scalar_one()
    if held >= MAX_PASSKEYS_PER_IDENTITY:
        raise PasskeyLimitReachedError(MAX_PASSKEYS_PER_IDENTITY)


async def begin_registration(db: AsyncSession, config: GatewayConfig, identity: User) -> dict[str, Any]:
    """``exclude_credentials`` is safe to publish since the caller is signed in; user verification
    is only preferred so a PIN-less hardware key works.
    """
    relying_party = require_relying_party(config)
    existing = await _credentials_for(db, identity.id, relying_party.rp_id)
    # Refused here as well as after verification; the later check holds, but refusing after the
    # person touched their key is worse.
    await _refuse_at_the_ceiling(db, identity.id)
    options = generate_registration_options(
        rp_id=relying_party.rp_id,
        rp_name=relying_party.name,
        # The identity's UUID, not its email: an opaque handle the authenticator files the
        # credential under, which would go stale if the address changed.
        user_id=identity.id.bytes,
        user_name=identity.email or "operator",
        user_display_name=identity.full_name or identity.email or "otari operator",
        exclude_credentials=[
            PublicKeyCredentialDescriptor(id=base64url_to_bytes(credential.credential_id)) for credential in existing
        ],
        authenticator_selection=AuthenticatorSelectionCriteria(
            resident_key=ResidentKeyRequirement.REQUIRED,
            user_verification=UserVerificationRequirement.PREFERRED,
        ),
    )
    await _issue_challenge(db, options.challenge, ceremony="registration", user_id=identity.id)
    parsed: dict[str, Any] = json.loads(options_to_json(options))
    return parsed


async def finish_registration(
    db: AsyncSession,
    config: GatewayConfig,
    identity: User,
    response: dict[str, Any],
    name: str | None,
) -> WebAuthnCredential:
    """The challenge must be one this identity was issued; the caller's commit retires it, so every
    refusal leaves it spendable for a retry.
    """
    relying_party = require_relying_party(config)
    challenge = _challenge_of(response)
    issued_to = await _spend_challenge(db, challenge, ceremony="registration")
    if issued_to != identity.id:
        raise PasskeyCeremonyError

    try:
        verified = verify_registration_response(
            credential=response,
            expected_challenge=challenge,
            expected_rp_id=relying_party.rp_id,
            expected_origin=list(relying_party.origins),
        )
    except (InvalidRegistrationResponse, InvalidJSONStructure, ValueError) as exc:
        # The library's reason helps debug a failed registration and names no secret; the caller
        # still gets one sentence.
        logger.info("Passkey registration did not verify for identity %s: %s", identity.id, exc)
        raise PasskeyCeremonyError from None

    # Every credential, not just the current relying-party ID's: the unique constraint is
    # ``(user_id, name)`` with no rp_id. ``exclude_credentials`` stays relying-party scoped.
    existing = await _all_credentials_for(db, identity.id)
    await _refuse_at_the_ceiling(db, identity.id)

    credential = WebAuthnCredential(
        user_id=identity.id,
        credential_id=bytes_to_base64url(verified.credential_id),
        public_key=bytes_to_base64url(verified.credential_public_key),
        rp_id=relying_party.rp_id,
        sign_count=verified.sign_count,
        transports=_transports_of(response),
        backed_up=verified.credential_backed_up,
        aaguid=verified.aaguid,
        name=_unique_name(name, existing),
    )
    db.add(credential)
    try:
        await db.flush()
    except IntegrityError as exc:
        await db.rollback()
        # The unique index decides, since concurrent ceremonies would both pass a SELECT.
        logger.info("Passkey registration collided with an existing credential: %s", exc)
        raise PasskeyAlreadyRegisteredError from None
    return credential


def _transports_of(response: dict[str, Any]) -> list[str]:
    """Advisory hints for the next ceremony, so an authenticator reporting nothing or something
    unexpected costs a hint, not a registration.
    """
    raw = response.get("response", {}).get("transports") if isinstance(response.get("response"), dict) else None
    if not isinstance(raw, list):
        return []
    # Bounded because this is the one field stored as the client sent it; a longer invented name
    # loses a hint, not a registration.
    return [item for item in raw if isinstance(item, str) and len(item) <= 32][:8]


def _unique_name(requested: str | None, existing: list[WebAuthnCredential]) -> str:
    """A requested name that collides is refused; a defaulted one is numbered, or the ``(user_id,
    name)`` constraint would reject registering several unnamed passkeys.
    """
    taken = {credential.name for credential in existing}
    if requested is not None:
        cleaned = requested.strip()
        if cleaned:
            if cleaned in taken:
                raise PasskeyNameTakenError(cleaned)
            return cleaned
    if DEFAULT_PASSKEY_NAME not in taken:
        return DEFAULT_PASSKEY_NAME
    for suffix in range(2, MAX_PASSKEYS_PER_IDENTITY + 2):
        candidate = f"{DEFAULT_PASSKEY_NAME} {suffix}"
        if candidate not in taken:
            return candidate
    raise PasskeyNameTakenError(DEFAULT_PASSKEY_NAME)


async def begin_authentication(db: AsyncSession, config: GatewayConfig) -> dict[str, Any]:
    """The empty ``allowCredentials`` is deliberate: a list would let anyone ask which passkeys this
    deployment holds.
    """
    relying_party = require_relying_party(config)
    options = generate_authentication_options(
        rp_id=relying_party.rp_id,
        user_verification=UserVerificationRequirement.PREFERRED,
    )
    await _issue_challenge(db, options.challenge, ceremony="authentication", user_id=None)
    parsed: dict[str, Any] = json.loads(options_to_json(options))
    return parsed


async def finish_authentication(db: AsyncSession, config: GatewayConfig, response: dict[str, Any]) -> User:
    """Order matters: challenge, credential under the current relying-party ID, signature, then
    identity still active.
    """
    relying_party = require_relying_party(config)
    # Every challenge failure is re-raised as the sign-in failure, since a different status would
    # reveal which half was wrong on this unauthenticated path.
    try:
        challenge = _challenge_of(response)
        await _spend_challenge(db, challenge, ceremony="authentication")
    except PasskeyCeremonyError:
        raise PasskeySignInFailedError from None

    raw_id = response.get("rawId") or response.get("id")
    if not isinstance(raw_id, str):
        raise PasskeySignInFailedError
    row = (
        await db.execute(
            select(WebAuthnCredential, User)
            .join(User, col(User.id) == WebAuthnCredential.user_id)
            .where(
                col(WebAuthnCredential.credential_id) == raw_id,
                col(WebAuthnCredential.rp_id) == relying_party.rp_id,
            )
        )
    ).first()
    if row is None:
        raise PasskeySignInFailedError
    # Annotated rather than tuple-unpacked: a two-entity ``Row`` types as ``Any`` under mypy strict.
    credential: WebAuthnCredential = row[0]
    identity: User = row[1]
    if not identity.is_active:
        raise PasskeySignInFailedError

    try:
        verified = verify_authentication_response(
            credential=response,
            expected_challenge=challenge,
            expected_rp_id=relying_party.rp_id,
            expected_origin=list(relying_party.origins),
            credential_public_key=base64url_to_bytes(credential.public_key),
            credential_current_sign_count=credential.sign_count,
        )
    except (InvalidAuthenticationResponse, InvalidJSONStructure, ValueError) as exc:
        logger.info("Passkey assertion did not verify for credential %s: %s", credential.id, exc)
        raise PasskeySignInFailedError from None

    # The library refuses a counter that went backwards (the clone signal), so storing the new one
    # keeps the check meaningful; a constant 0 is normal.
    credential.sign_count = verified.new_sign_count
    credential.backed_up = verified.credential_backed_up
    credential.last_used_at = datetime.now(UTC)
    db.add(credential)
    return identity


async def list_credentials(db: AsyncSession, user_id: uuid.UUID) -> list[WebAuthnCredential]:
    """Not filtered by relying-party ID, or a moved ID would hide orphaned rows people need to
    delete.
    """
    result = await db.execute(
        select(WebAuthnCredential)
        .where(col(WebAuthnCredential.user_id) == user_id)
        .order_by(col(WebAuthnCredential.created_at))
    )
    return list(result.scalars().all())


async def rename_credential(
    db: AsyncSession, user_id: uuid.UUID, credential_id: uuid.UUID, name: str
) -> WebAuthnCredential:
    """Scoped to ``user_id`` in the same statement that finds the row, so another identity's passkey
    is indistinguishable from one that does not exist.
    """
    credential = await _owned_credential(db, user_id, credential_id)
    cleaned = name.strip()
    if not cleaned:
        raise PasskeyNameTakenError(name)
    if cleaned == credential.name:
        return credential
    clash = (
        await db.execute(
            select(func.count())
            .select_from(WebAuthnCredential)
            .where(
                col(WebAuthnCredential.user_id) == user_id,
                col(WebAuthnCredential.name) == cleaned,
                col(WebAuthnCredential.id) != credential_id,
            )
        )
    ).scalar_one()
    if clash:
        raise PasskeyNameTakenError(cleaned)
    credential.name = cleaned
    db.add(credential)
    return credential


async def delete_credential(db: AsyncSession, user_id: uuid.UUID, credential_id: uuid.UUID) -> None:
    """Deleting the last one is allowed: email and password still work, and refusing would strand
    someone whose authenticator is lost.
    """
    credential = await _owned_credential(db, user_id, credential_id)
    await db.delete(credential)


async def _owned_credential(db: AsyncSession, user_id: uuid.UUID, credential_id: uuid.UUID) -> WebAuthnCredential:
    credential = (
        await db.execute(
            select(WebAuthnCredential).where(
                col(WebAuthnCredential.id) == credential_id,
                col(WebAuthnCredential.user_id) == user_id,
            )
        )
    ).scalar_one_or_none()
    if credential is None:
        raise PasskeyNotFoundError(credential_id)
    return credential


async def has_any_credential(db: AsyncSession, config: GatewayConfig) -> bool:
    """Scoped to the current relying-party ID because rows under a previous one cannot answer; read
    by ``GET /v1/bootstrap``.
    """
    relying_party = config.webauthn_relying_party
    if relying_party is None:
        return False
    found = (
        await db.execute(
            select(col(WebAuthnCredential.id)).where(col(WebAuthnCredential.rp_id) == relying_party.rp_id).limit(1)
        )
    ).first()
    return found is not None


def to_public(credential: WebAuthnCredential, *, relying_party_id: str | None) -> WebAuthnCredentialPublic:
    """Carries no key material. ``relying_party_id`` is passed in so this stays a pure projection,
    and it decides ``is_usable``.
    """
    return WebAuthnCredentialPublic(
        id=credential.id,
        name=credential.name,
        credential_id=credential.credential_id,
        rp_id=credential.rp_id,
        is_usable=relying_party_id is not None and credential.rp_id == relying_party_id,
        transports=list(credential.transports),
        backed_up=credential.backed_up,
        created_at=credential.created_at,
        last_used_at=credential.last_used_at,
    )
