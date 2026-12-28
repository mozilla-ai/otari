import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, ClassVar

from sqlalchemy import JSON, CheckConstraint, DateTime, Enum, ForeignKey, Index, String, Uuid, false, func
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.orm.attributes import flag_modified

from gateway.core.change_audit import ScopeKind
from gateway.models.base import Base, KeyScopeColumn, UtcDateTime
from gateway.types.key_scope import KeyScopeSet

MAX_END_USER_BUDGETS = 100
# Prefixes the owner minted for an organization's service key. Not a UUID, so it
# is never mistaken for a member's attribution row.
SERVICE_KEY_OWNER_ID_PREFIX = "svc_"
MAX_FEDERATION_RULES_PER_KEY = 20


class DisabledReason(StrEnum):
    """Represents the reason an API key cannot be enabled.

    Every reason blocks the key's owner. Some also block an operator, which
    ``operator_may_clear`` records. A key with no reason set can be enabled by
    its owner.
    """

    OPERATOR = ("operator", True)
    """Disabled by an operator, or by a removal from the key's workspace or organization."""
    REVOKED = ("revoked", False)
    """The credential was revoked. No caller can enable the key."""

    operator_may_clear: bool

    def __new__(cls, value: str, operator_may_clear: bool) -> "DisabledReason":
        member = str.__new__(cls, value)
        member._value_ = value
        member.operator_may_clear = operator_may_clear
        return member


class APIKey(Base):
    __tablename__ = "api_keys"
    __audit_scope__: ClassVar[tuple[ScopeKind, str]] = ("workspace", "workspace_id")
    __audited__: ClassVar[tuple[str, ...]] = (
        "key_name",
        "user_id",
        "expires_at",
        "is_active",
        "self_service",
        "disabled_reason",
        "exclude_from_budget",
        "reject_user_mismatch",
        "capture_agent_telemetry",
        "allowed_models",
        "allowed_tools",
        "scopes",
        "is_service_key",
        "end_user_budget_id",
        "end_user_budget_ids",
        "max_end_users",
    )
    __audited_secrets__: ClassVar[tuple[str, ...]] = ("key_hash",)

    __table_args__ = (
        # One row per config.yml entry, so replicas starting at once conflict here instead of
        # inserting twice. NULLs are distinct, so every other key is unconstrained.
        Index("uq_api_keys_config_name", "config_name", unique=True),
    )

    id: Mapped[str] = mapped_column(primary_key=True)
    key_hash: Mapped[str] = mapped_column(unique=True, index=True)
    # RESTRICT: deleting a workspace must not silently delete its keys, usage, aliases, and
    # policies.
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    # Display-only. NULL for keys minted before the column, since the plaintext is unrecoverable.
    key_prefix: Mapped[str | None] = mapped_column()
    # Display-only. NULL for keys minted before the column, since the plaintext is unrecoverable.
    key_suffix: Mapped[str | None] = mapped_column()
    key_name: Mapped[str | None] = mapped_column()
    user_id: Mapped[str | None] = mapped_column(ForeignKey("users.user_id", ondelete="CASCADE"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    is_active: Mapped[bool] = mapped_column(default=True)
    # NULL where the key predates the column. Demoting a member to viewer switches off only the true
    # ones.
    self_service: Mapped[bool | None] = mapped_column(default=None)
    disabled_reason: Mapped[DisabledReason | None] = mapped_column(
        Enum(
            DisabledReason,
            native_enum=False,
            length=16,
            values_callable=lambda members: [member.value for member in members],
            validate_strings=True,
        ),
        default=None,
    )
    # Requests on this key are logged with their computed cost but skip budget reservation; their
    # spend is never written to User.spend and never gates enforcement.
    exclude_from_budget: Mapped[bool] = mapped_column(default=False)
    # NULL inherits the deployment-wide setting. Only decides the 403: spend binds to this key's own
    # user either way.
    reject_user_mismatch: Mapped[bool | None] = mapped_column(default=None)
    # NULL inherits the deployment-wide setting. Usage capture and billing are unaffected; this only
    # gates the content-free agent_telemetry row.
    capture_agent_telemetry: Mapped[bool | None] = mapped_column(default=None)
    # NULL = unrestricted, [] = deny all, else canonical instance:model entries (with instance:* /
    # instance:prefix* wildcards).
    allowed_models: Mapped[list[str] | None] = mapped_column(JSON)
    # NULL inherits the user's, then the tools allowed_models names the deprecated way (see
    # services/model_access.py). [] = no tool, '*' = every search tool.
    allowed_tools: Mapped[list[str] | None] = mapped_column(JSON)
    # Stored normalized. Defaults to no scope, so a row written without naming any reaches only the
    # open catalog reads.
    scopes: Mapped[KeyScopeSet] = mapped_column(KeyScopeColumn, nullable=False, server_default="[]")
    # Each end user is a ``users`` row owned by the key's user (``users.parent_user_id``), so a key
    # only bills end users in its owner's scope.
    is_service_key: Mapped[bool] = mapped_column(default=False, server_default=false())
    # NULL leaves end users uncapped. Changing it does not move end users already created.
    end_user_budget_id: Mapped[str | None] = mapped_column(
        ForeignKey("budgets.budget_id", ondelete="SET NULL"), index=True
    )
    # Budgets a request may start a new end user on, named with ``Otari-End-User-Budget``. NULL
    # means the default alone; deleting a budget removes it from every list.
    end_user_budget_ids: Mapped[list[str] | None] = mapped_column(JSON)
    max_end_users: Mapped[int | None] = mapped_column(default=None)

    # Set only while config.yml declares this key. A start writes the declared settings back when
    # the entry's digest differs from ``declared_digest``.
    config_name: Mapped[str | None] = mapped_column(default=None)
    # A digest of the config.yml entry last written over this key, its secret's
    # hash included, so changing the entry or the secret writes it back.
    declared_digest: Mapped[str | None] = mapped_column(String(64), default=None)

    metadata_: Mapped[dict[str, Any]] = mapped_column("metadata", JSON, default=dict)

    user = relationship("User", back_populates="api_keys")
    usage_logs = relationship("UsageLog", back_populates="api_key", passive_deletes=True)

    def clear_last_used(self) -> None:
        """Written even when the row was read as unused: another transaction may have recorded a use since."""
        self.last_used_at = None
        flag_modified(self, "last_used_at")

    def is_organization_service_key(self) -> bool:
        """True for an organization's own self-service service key; only an operator's service key
        starts end users on the deployment's budgets.
        """
        return bool(self.is_service_key and self.self_service)

    def assignable_end_user_budgets(self) -> list[str]:
        if self.end_user_budget_ids is not None:
            return list(self.end_user_budget_ids)
        return [self.end_user_budget_id] if self.end_user_budget_id else []

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "key_prefix": self.key_prefix,
            "key_suffix": self.key_suffix,
            "key_name": self.key_name,
            "user_id": self.user_id,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "last_used_at": self.last_used_at.isoformat() if self.last_used_at else None,
            "expires_at": self.expires_at.isoformat() if self.expires_at else None,
            "is_active": self.is_active,
            "exclude_from_budget": self.exclude_from_budget,
            "reject_user_mismatch": self.reject_user_mismatch,
            "capture_agent_telemetry": self.capture_agent_telemetry,
            "allowed_models": self.allowed_models,
            "allowed_tools": self.allowed_tools,
            "scopes": list(self.scopes),
            "is_service_key": self.is_service_key,
            "end_user_budget_id": self.end_user_budget_id,
            "end_user_budget_ids": self.assignable_end_user_budgets(),
            "max_end_users": self.max_end_users,
            "config_name": self.config_name,
            "metadata": self.metadata_,
        }


class APIKeyFederationRule(Base):
    """Issuer and audience alone never suffice, so a rule names a subject or email; a member's rule
    matches only in the exchange that names it by id.
    """

    __tablename__ = "api_key_federation_rules"
    __audit_scope__: ClassVar[tuple[ScopeKind, str]] = ("api_key", "api_key_id")
    __audited__: ClassVar[tuple[str, ...]] = ("issuer", "audience", "subject", "email", "member_managed")
    __table_args__ = (
        CheckConstraint("subject IS NOT NULL OR email IS NOT NULL", name="ck_api_key_federation_rules_principal"),
        Index("ix_api_key_federation_rules_issuer_audience", "issuer", "audience"),
    )

    id: Mapped[str] = mapped_column(String, primary_key=True)
    api_key_id: Mapped[str] = mapped_column(
        String, ForeignKey("api_keys.id", ondelete="CASCADE"), nullable=False, index=True
    )
    issuer: Mapped[str] = mapped_column(String, nullable=False)
    audience: Mapped[str] = mapped_column(String, nullable=False)
    subject: Mapped[str | None] = mapped_column(String, default=None)
    # Stored lower case; compared with the token's email only when the token says it is verified.
    email: Mapped[str | None] = mapped_column(String, default=None)
    member_managed: Mapped[bool] = mapped_column(default=False, server_default=false())
    created_at: Mapped[datetime] = mapped_column(
        UtcDateTime(), default=lambda: datetime.now(UTC), server_default=func.now()
    )
