"""Tables the identity domain owns."""

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any, Final, Literal

from sqlalchemy import JSON, Enum, ForeignKey, Index, String, Text, UniqueConstraint, Uuid, func, true
from sqlalchemy.orm import Mapped, mapped_column

from gateway.models.base import Base, KeyScopeColumn, UtcDateTime
from gateway.models.money import UsdCost
from gateway.types.key_scope import KeyScopeSet

MAX_EMAIL_LENGTH = 255
MAX_PROVIDER_LENGTH = 255
MAX_SUBJECT_LENGTH = 255
MAX_BLOCK_REASON_LENGTH = 500
MAX_ACCESS_TOKEN_NAME_LENGTH = 100
MAX_DYNAMIC_CLIENT_NAME_LENGTH = 100

# What an OAuth app approval redeems to.
AppCredential = Literal["api_key", "access_token"]
APP_CREDENTIAL_API_KEY: Final = "api_key"
APP_CREDENTIAL_ACCESS_TOKEN: Final = "access_token"

OIDC_PROVIDER_PREFIX = "oidc:"
# An issuer is named as a provider by prefixing it, so the room for one is what the provider column
# holds less the prefix. Stated here rather than at each boundary, because a limit split between
# two places drifts.
MAX_OIDC_ISSUER_LENGTH = MAX_PROVIDER_LENGTH - len(OIDC_PROVIDER_PREFIX)


class EmailAssertion(StrEnum):
    """What a provider says about the email address it returns.

    NOTE: A provider that sends no claim is ``UNASSERTED``, not ``UNVERIFIED``.
    """

    UNASSERTED = "unasserted"
    UNVERIFIED = "unverified"
    VERIFIED = "verified"

    @classmethod
    def from_claim(cls, email_verified: bool | None) -> "EmailAssertion":
        """Return the assertion for a provider's tri-state ``email_verified`` claim."""
        if email_verified is None:
            return cls.UNASSERTED
        return cls.VERIFIED if email_verified else cls.UNVERIFIED


class AddressAuthority(StrEnum):
    """What established an identity's sign-in address.

    ``proves_the_holder`` is what ``email_proven_at`` records. An authority that could assert
    any address answers false, because its word is not evidence that the holder controls it.
    """

    MAILBOX = ("mailbox", True)
    """A link that reached the inbox, so whoever opened it receives mail at the address."""

    OPERATOR = ("operator", True)
    """Deployment authority supplied it, which sits above every organization here."""

    ORGANIZATION = ("organization", False)
    """One organization's word for an address any organization could have claimed."""

    SESSION = ("session", False)
    """A dashboard session, which says who is calling and nothing about who receives mail at the address."""

    TRUSTED_PROVIDER = ("trusted_provider", True)
    """A provider no tenant can configure, reporting this address verified.

    NOTE: An organization's own connection is a provider too and is never this. A caller
    must establish that no tenant sets what the provider says before naming this member.
    """

    proves_the_holder: bool

    def __new__(cls, value: str, proves_the_holder: bool) -> "AddressAuthority":
        member = str.__new__(cls, value)
        member._value_ = value
        member.proves_the_holder = proves_the_holder
        return member


class ProviderSignInRefusal(StrEnum):
    """Why a provider sign-in cannot reach the account that holds the address it asserted.

    ``advice`` is what the person can do about it, and it differs by member: two of the three name a
    credential of their own, and the third names none this reads.
    """

    HOLDS_A_PASSWORD = (
        "holds_a_password",
        "Sign in with its password, or reset the password if you have forgotten it or never confirmed the address.",
    )
    """A password is its way in, and an address a provider asserts is not one.

    NOTE: The advice names the reset as well, because a password on an address nobody has confirmed
    does not open a session either, and a reset is what resolves both.
    """

    NAMES_ANOTHER_PROVIDER = ("names_another_provider", "Sign in with the provider that account uses.")
    """A second way in would be a second account, so the provider it names is the only one."""

    NAMES_NO_WAY_IN = (
        "names_no_way_in",
        "Sign in with a passkey if the account holds one, or ask whoever administers this deployment to restore it.",
    )
    """Nothing this reads names a way in. A passkey is not read here, so the advice names it as a possibility."""

    advice: str

    def __new__(cls, value: str, advice: str) -> "ProviderSignInRefusal":
        member = str.__new__(cls, value)
        member._value_ = value
        member.advice = advice
        return member


class MailedLinkStatus(StrEnum):
    """Whether a mailed verification or password reset link can still be used.

    NOTE: ``INVALID`` covers a link that was never issued and one already used, because a used link's hash is gone.
    """

    VALID = "valid"
    EXPIRED = "expired"
    INVALID = "invalid"


@dataclass(frozen=True)
class ProviderIdentity:
    """What a provider has proven about the person who signed in.

    ``(provider, subject)`` names the person at the provider.
    ``provider`` is an open string, because a customer's own OIDC connections are not enumerable.
    """

    provider: str
    subject: str
    email: str | None
    full_name: str | None
    email_verified: EmailAssertion

    def __post_init__(self) -> None:
        for name, value, limit in (
            ("provider", self.provider, MAX_PROVIDER_LENGTH),
            ("subject", self.subject, MAX_SUBJECT_LENGTH),
        ):
            if not value or len(value) > limit:
                msg = f"A provider identity's {name} must hold 1 to {limit} characters"
                raise ValueError(msg)
        if self.email is not None and len(self.email) > MAX_EMAIL_LENGTH:
            msg = f"A provider identity's email must hold at most {MAX_EMAIL_LENGTH} characters"
            raise ValueError(msg)


class OAuthIdentityLink(Base):
    """A provider identity linked to one account.

    The primary key is the provider's ``(provider, subject)`` pair, which names one person at that provider.
    An account holds at most one link per provider.

    NOTE: ``asserted_email`` and ``email_assertion`` record what the provider last asserted, refreshed
    on each sign-in. They must not resolve which account an identity signs in as, which is what
    ``(provider, subject)`` is for: a provider asserting somebody else's address must not reach their account.
    Finding the accounts an address reaches, so that blocking it ends their sessions, is a read they do serve.
    """

    __tablename__ = "oauth_identity_link"
    __table_args__ = (UniqueConstraint("user_id", "provider", name="uq_oauth_identity_link_user_provider"),)

    provider: Mapped[str] = mapped_column(String(MAX_PROVIDER_LENGTH), primary_key=True)
    subject: Mapped[str] = mapped_column(String(MAX_SUBJECT_LENGTH), primary_key=True)
    # The unique constraint above leads with this column, so it also serves as the column's index.
    user_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("user.id", ondelete="CASCADE"), nullable=False)
    asserted_email: Mapped[str | None] = mapped_column(String(MAX_EMAIL_LENGTH))
    email_assertion: Mapped[EmailAssertion] = mapped_column(
        Enum(
            EmailAssertion,
            native_enum=False,
            length=16,
            values_callable=lambda members: [member.value for member in members],
            validate_strings=True,
        )
    )
    linked_at: Mapped[datetime] = mapped_column(
        UtcDateTime(), default=lambda: datetime.now(UTC), server_default=func.now()
    )


class BlockedEmail(Base):
    """An address or a domain the deployment's operator has blocked from holding an account.

    ``pattern`` is a whole address or a domain, normalized by ``core.email_domains.blocklist_entry``; a
    domain also blocks its subdomains. A blocked address cannot sign up, be added or invited, or sign in.
    """

    __tablename__ = "blocked_email"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    pattern: Mapped[str] = mapped_column(String(MAX_EMAIL_LENGTH), unique=True, nullable=False)
    reason: Mapped[str | None] = mapped_column(String(MAX_BLOCK_REASON_LENGTH))
    created_by_user_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("user.id", ondelete="SET NULL"), index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        UtcDateTime(), default=lambda: datetime.now(UTC), server_default=func.now()
    )

    @property
    def is_domain(self) -> bool:
        """Whether the entry blocks a whole domain rather than one address."""
        return "@" not in self.pattern


class ErasedAccount(Base):
    """An account deleted at its own request: its old id and when, and nothing that names the person.

    The record of the erasure, and what to erase again after restoring a backup taken before it.
    """

    __tablename__ = "erased_account"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True)
    erased_at: Mapped[datetime] = mapped_column(
        UtcDateTime(), default=lambda: datetime.now(UTC), server_default=func.now()
    )


def is_organization_connection_provider(provider: str | None) -> bool:
    """Whether ``provider`` names an organization's own OIDC connection rather than a built-in one.

    NOTE: ``oidc_flow_provider`` writes a connection id under the same prefix, so this is true of a
    pending-flow provider as well. Callers holding one must not read it as an identity provider.
    """
    return provider is not None and provider.startswith(OIDC_PROVIDER_PREFIX)


def oidc_identity_provider(issuer: str) -> str:
    """Return the identity provider naming everyone this OIDC issuer vouches for.

    The same value for every organization whose connection resolves to this issuer: the
    issuer is who proved the person's identity, not which organization's connection reached it.

    Raises:
        ValueError: The provider value is too long to store.

    """
    provider = f"{OIDC_PROVIDER_PREFIX}{issuer}"
    if len(provider) > MAX_PROVIDER_LENGTH:
        msg = (
            f"An OIDC issuer identifies a provider too long to store: "
            f"{len(provider)} characters, at most {MAX_PROVIDER_LENGTH} allowed"
        )
        raise ValueError(msg)
    return provider


def oidc_flow_provider(connection_id: uuid.UUID) -> str:
    """Return the pending-flow provider value naming one organization's OIDC connection.

    Distinct per connection even where two organizations share one issuer, because only a
    connection carries the client credentials a sign-in attempt resolves against.
    """
    return f"{OIDC_PROVIDER_PREFIX}{connection_id}"


class OIDCConnection(Base):
    """One organization's connection to its own OIDC identity provider.

    An organization holds at most one connection, by the unique constraint on
    ``organization_id``. ``issuer`` is the organization's own claim; ``resolved_issuer`` is
    what discovery confirmed it to be.

    NOTE: ``resolved_issuer`` carries no unique constraint. Two organizations may configure
    one shared identity provider, and a sign-in attempt narrows among them by other means.
    """

    __tablename__ = "oidc_connection"
    __table_args__ = (
        UniqueConstraint("organization_id", name="uq_oidc_connection_organization_id"),
        Index("ix_oidc_connection_resolved_issuer", "resolved_issuer"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    organization_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("organization.id", ondelete="CASCADE"), nullable=False
    )
    issuer: Mapped[str] = mapped_column(String(255), nullable=False)
    resolved_issuer: Mapped[str] = mapped_column(String(255), nullable=False)
    client_id: Mapped[str] = mapped_column(String(255), nullable=False)
    encrypted_client_secret: Mapped[str] = mapped_column(Text, nullable=False)
    client_secret_last4: Mapped[str] = mapped_column(String(4), nullable=False)
    display_name: Mapped[str] = mapped_column(String(100), nullable=False)
    default_role: Mapped[str] = mapped_column(String(32), nullable=False, default="member", server_default="member")
    enabled: Mapped[bool] = mapped_column(nullable=False, default=True, server_default=true())
    discovery_document: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    discovered_at: Mapped[datetime] = mapped_column(UtcDateTime(), nullable=False)
    first_sign_in_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    created_at: Mapped[datetime] = mapped_column(
        UtcDateTime(), default=lambda: datetime.now(UTC), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        UtcDateTime(),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
        server_default=func.now(),
    )


__all__ = [
    "APP_CREDENTIAL_ACCESS_TOKEN",
    "APP_CREDENTIAL_API_KEY",
    "AddressAuthority",
    "AppCredential",
    "MAX_ACCESS_TOKEN_NAME_LENGTH",
    "MAX_BLOCK_REASON_LENGTH",
    "MAX_DYNAMIC_CLIENT_NAME_LENGTH",
    "BlockedEmail",
    "EmailAssertion",
    "MailedLinkStatus",
    "OAuthDynamicClient",
    "OAuthIdentityLink",
    "OIDCConnection",
    "PersonalAccessToken",
    "ProviderIdentity",
    "ProviderSignInRefusal",
    "is_organization_connection_provider",
    "oidc_flow_provider",
    "oidc_identity_provider",
]


class OAuthAppGrant(Base):
    """A short-lived, single-use approval to mint an app key. No credentials are stored."""

    __tablename__ = "oauth_app_grants"
    code_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    client_id: Mapped[str] = mapped_column(String(128))
    redirect_uri: Mapped[str] = mapped_column(String(2048))
    challenge: Mapped[str] = mapped_column(String(43))
    user_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("user.id", ondelete="CASCADE"), index=True)
    # Null for an access token, which reads as the person rather than billing a workspace.
    workspace_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="CASCADE"), index=True
    )
    # What the approval redeems to: an API key, or an access token for an MCP client.
    credential: Mapped[str] = mapped_column(String(16), default=APP_CREDENTIAL_API_KEY, server_default="api_key")
    # The organization an access token reads, picked on the consent screen. Null for an API key.
    organization_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("organization.id", ondelete="CASCADE"), default=None
    )
    # The scopes the app's registration held when the person approved it. No
    # default, so a grant cannot be written without them and redeem to a key
    # that reaches nothing.
    scopes: Mapped[KeyScopeSet] = mapped_column(KeyScopeColumn, nullable=False)
    expires_at: Mapped[datetime] = mapped_column(UtcDateTime(), index=True)
    # What the person approved for the key itself: a lifetime spending limit, and
    # how long it lives from the moment it is minted. Null is no limit, no expiry.
    spend_limit: Mapped[Decimal | None] = mapped_column(UsdCost(), default=None)
    key_lifetime_sec: Mapped[int | None] = mapped_column(default=None)


class PersonalAccessToken(Base):
    """A person's own credential for reading one organization as them, from an agent or a script.

    It authenticates what a dashboard session does, for safe methods only, so it never writes,
    and in the organization it was created for whatever the dashboard has switched to since.
    A row is either a token the person created, or an MCP client's sign-in: a short-lived
    access token, accepted only through ``/mcp``, renewed by a refresh token that rotates on
    each use. Only SHA-256 hashes are stored. CASCADE on the identity and the organization.
    """

    __tablename__ = "personal_access_token"
    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("user.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(MAX_ACCESS_TOKEN_NAME_LENGTH))
    token_hash: Mapped[str] = mapped_column(String(64), unique=True)
    # The token's last characters, so a person can tell two of theirs apart.
    token_suffix: Mapped[str] = mapped_column(String(8))
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=lambda: datetime.now(UTC))
    last_used_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    # When the token, or an MCP client's sign-in with every renewal, ends.
    expires_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    organization_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("organization.id", ondelete="CASCADE"), index=True, default=None
    )
    # The MCP client a sign-in belongs to; null for a token the person created.
    client_id: Mapped[str | None] = mapped_column(String(128), default=None)
    # A sign-in's current access token ends here, well before ``expires_at``.
    access_expires_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    refresh_token_hash: Mapped[str | None] = mapped_column(String(64), unique=True, default=None)
    # The refresh token just rotated out. Presented again, it ends the sign-in, since only a
    # copy someone else kept would still be in use.
    previous_refresh_token_hash: Mapped[str | None] = mapped_column(String(64), index=True, default=None)


class OAuthDynamicClient(Base):
    """An OAuth client that registered itself (RFC 7591), such as an MCP client on someone's laptop.

    Nobody vouches for it, so an approval it is given only ever redeems to the approving person's
    read-only access token, and the consent screen says it is unverified.
    """

    __tablename__ = "oauth_dynamic_client"
    client_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    client_name: Mapped[str] = mapped_column(String(MAX_DYNAMIC_CLIENT_NAME_LENGTH))
    redirect_uris: Mapped[list[str]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=lambda: datetime.now(UTC))
    # When someone first approved it. A registration nobody approves is pruned.
    authorized_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None, index=True)
