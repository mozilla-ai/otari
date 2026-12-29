import uuid
from datetime import UTC, datetime
from typing import ClassVar, Literal

from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
    Uuid,
    false,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from gateway.core.change_audit import ScopeKind
from gateway.models.base import Base, UtcDateTime


class ModelAlias(Base):
    """NULLs are distinct in unique indexes on both engines, hence a composite constraint plus a
    partial index.
    """

    __tablename__ = "model_aliases"
    __audit_scope__: ClassVar[tuple[ScopeKind, str]] = ("workspace", "workspace_id")
    __audited__: ClassVar[tuple[str, ...]] = ("name", "target")
    __table_args__ = (
        # Workspace-scoped, so two workspaces can each hold a ``fast`` pointing elsewhere; this
        # relies on ``services/alias_service`` keying resolution by workspace too.
        UniqueConstraint("workspace_id", "name", "user_id", name="uq_model_aliases_workspace_name_user"),
        Index(
            "uq_model_aliases_workspace_global_name",
            "workspace_id",
            "name",
            unique=True,
            sqlite_where=text("user_id IS NULL"),
            postgresql_where=text("user_id IS NULL"),
        ),
    )

    id: Mapped[str] = mapped_column(primary_key=True, default=lambda: str(uuid.uuid4()))
    # No index of its own: both constraints lead with ``workspace_id`` and carry ``name`` second,
    # and resolution goes through the process-wide alias cache.
    name: Mapped[str] = mapped_column()
    target: Mapped[str] = mapped_column()
    user_id: Mapped[str | None] = mapped_column(ForeignKey("users.user_id", ondelete="CASCADE"), index=True)
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


class ProviderCredential(Base):
    """Nothing serves on it: at startup each row moves onto a same-named hosted provider
    (``migrate_deployment_providers``).
    """

    __tablename__ = "provider_credentials"

    instance: Mapped[str] = mapped_column(primary_key=True)
    provider_type: Mapped[str | None] = mapped_column()
    api_base: Mapped[str | None] = mapped_column()
    encrypted_api_key: Mapped[str | None] = mapped_column()
    last4: Mapped[str | None] = mapped_column()
    # A Bedrock instance keeps its ``aws_secret_access_key`` here, so it is held encrypted like
    # ``encrypted_api_key``.
    encrypted_client_args: Mapped[str | None] = mapped_column(default=None)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


class ProviderEndpoint(Base):
    """Reached as ``<name>:<model>``, resolving only for its owner ahead of the deployment's
    instances; the owner pays upstream, so requests never count toward a budget.
    """

    __tablename__ = "provider_endpoints"
    __table_args__ = (
        UniqueConstraint("workspace_id", "name", "user_id", name="uq_provider_endpoints_workspace_name_user"),
        Index(
            "uq_provider_endpoints_workspace_shared_name",
            "workspace_id",
            "name",
            unique=True,
            sqlite_where=text("user_id IS NULL"),
            postgresql_where=text("user_id IS NULL"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    # No index of its own: both constraints above lead with it.
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="CASCADE"), nullable=False
    )
    user_id: Mapped[str | None] = mapped_column(ForeignKey("users.user_id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(64))
    # The any-llm implementation, which picks the wire; not a routing key.
    provider: Mapped[str] = mapped_column(String(64))
    api_base: Mapped[str] = mapped_column(String(1024))
    encrypted_api_key: Mapped[str | None] = mapped_column()
    last4: Mapped[str | None] = mapped_column(String(8))
    # Fields sent in every request body beneath the caller's own; held encrypted because a model
    # server behind an edge can want a credential among them.
    encrypted_default_params: Mapped[str | None] = mapped_column(default=None)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


class HostedProvider(Base):
    """The deployment's own credential for a request that brings none, asked only after every
    upstream rung misses.
    """

    __tablename__ = "hosted_providers"
    __table_args__ = (UniqueConstraint("name", name="uq_hosted_providers_name"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(64), default=lambda context: context.get_current_parameters()["provider"])
    provider: Mapped[str] = mapped_column(String(64))
    encrypted_api_key: Mapped[str | None] = mapped_column()
    api_key_last4: Mapped[str | None] = mapped_column(String(4))
    api_base: Mapped[str | None] = mapped_column(String(1024))
    # Bedrock's region and IAM pair as one encrypted JSON document: masking on the way out does not
    # protect a copy of the database.
    encrypted_client_args: Mapped[str | None] = mapped_column()
    enabled: Mapped[bool] = mapped_column(default=True)
    # Serve a model the roster does not list, as a ``config.yml`` instance does. A model the roster
    # switches off is still refused.
    serves_unlisted_models: Mapped[bool] = mapped_column(default=False, server_default=false())
    # A declaration only: shown in the catalog, nothing is enforced on it.
    zero_data_retention: Mapped[bool] = mapped_column(default=False, server_default=false())
    # RESTRICT because SET NULL would open the provider to everyone and CASCADE would destroy the
    # operator's credential.
    restricted_to_organization_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("organization.id", ondelete="RESTRICT"), index=True, default=None
    )
    # ISO country codes; None serves every country. Checked as well as
    # ``provider_supported_countries``.
    supported_countries: Mapped[list[str] | None] = mapped_column(JSON, default=None)
    # As the operator declares it: an ISO country code, ``EU``, or ``GLOBAL``. None is undeclared.
    data_location: Mapped[str | None] = mapped_column(String(16), default=None)
    # Where the operator declares the upstream's inference runs: ``local``,
    # ``private`` or ``cloud``, read by routing policies with ``eligibility``.
    # Every region inherits it. None is undeclared, and such a provider is never
    # eligible.
    routing_locality: Mapped[str | None] = mapped_column(String(16), default=None)
    terms_url: Mapped[str | None] = mapped_column(String(1024), default=None)
    privacy_url: Mapped[str | None] = mapped_column(String(1024), default=None)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), default=None, onupdate=lambda: datetime.now(UTC)
    )


class HostedProviderRegion(Base):
    """With no rows a provider serves as one region; otherwise the first enabled row in ``position``
    order whose countries admit the request serves.
    """

    __tablename__ = "hosted_provider_regions"
    __table_args__ = (UniqueConstraint("hosted_provider_id", "slug", name="uq_hosted_provider_regions_provider_slug"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    hosted_provider_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("hosted_providers.id", ondelete="CASCADE"), nullable=False, index=True
    )
    slug: Mapped[str] = mapped_column(String(32))
    label: Mapped[str] = mapped_column(String(64))
    position: Mapped[int] = mapped_column(Integer, default=0)
    enabled: Mapped[bool] = mapped_column(default=True)
    data_location: Mapped[str | None] = mapped_column(String(16), default=None)
    encrypted_api_key: Mapped[str | None] = mapped_column(default=None)
    api_key_last4: Mapped[str | None] = mapped_column(String(4), default=None)
    api_base: Mapped[str | None] = mapped_column(String(1024), default=None)
    encrypted_client_args: Mapped[str | None] = mapped_column(default=None)
    supported_countries: Mapped[list[str] | None] = mapped_column(JSON, default=None)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), default=None, onupdate=lambda: datetime.now(UTC)
    )


HostedModelDisabledReason = Literal["unpriced", "operator", "unavailable", "delisted"]
DISABLED_UNPRICED: HostedModelDisabledReason = "unpriced"
DISABLED_BY_OPERATOR: HostedModelDisabledReason = "operator"
DISABLED_UNAVAILABLE: HostedModelDisabledReason = "unavailable"
DISABLED_DELISTED: HostedModelDisabledReason = "delisted"


class HostedProviderModel(Base):
    """``provider`` is not a foreign key because config-declared providers have no row;
    ``disabled_reason`` is null exactly when on.
    """

    __tablename__ = "hosted_provider_models"
    __table_args__ = (UniqueConstraint("provider", "model", name="uq_hosted_provider_models_provider_model"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    provider: Mapped[str] = mapped_column(String(64))
    model: Mapped[str] = mapped_column(String(255))
    enabled: Mapped[bool] = mapped_column(default=True)
    disabled_reason: Mapped[HostedModelDisabledReason | None] = mapped_column(String(16), default=None)
    serves_unpriced: Mapped[bool] = mapped_column(default=False, server_default=false())
    delisted_since: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)
    delisted_misses: Mapped[int] = mapped_column(default=0, server_default="0")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), default=None, onupdate=lambda: datetime.now(UTC)
    )


class HostedProviderDisabledVendor(Base):
    """A row refuses every model of that vendor on that provider, including later-offered ones,
    while each model's own switch is kept.
    """

    __tablename__ = "hosted_provider_disabled_vendors"
    __table_args__ = (
        UniqueConstraint("provider", "vendor", name="uq_hosted_provider_disabled_vendors_provider_vendor"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    provider: Mapped[str] = mapped_column(String(64))
    vendor: Mapped[str] = mapped_column(String(128))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))


class ConfiguredProviderImport(Base):
    """Recorded so the entry is read once: afterwards the hosted provider serves the name, and
    removing it is not undone by the next start.
    """

    __tablename__ = "configured_provider_imports"

    name: Mapped[str] = mapped_column(String(64), primary_key=True)
    imported_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))


class WorkspaceHostedProviderAccess(Base):
    """No row means the workspace inherits the provider whole; a row switches it off or narrows it
    to ``models`` (null means all). A row in the inherited state is never stored.
    """

    __tablename__ = "workspace_hosted_provider_access"
    __audit_scope__: ClassVar[tuple[ScopeKind, str]] = ("workspace", "workspace_id")
    __audited__: ClassVar[tuple[str, ...]] = ("provider", "enabled", "models")
    __table_args__ = (
        UniqueConstraint("workspace_id", "provider", name="uq_workspace_hosted_provider_access_workspace_provider"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="CASCADE"), nullable=False, index=True
    )
    provider: Mapped[str] = mapped_column(String(64))
    enabled: Mapped[bool] = mapped_column(default=True)
    models: Mapped[list[str] | None] = mapped_column(JSON, default=None)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), default=None, onupdate=lambda: datetime.now(UTC)
    )


class WorkspaceProviderPolicy(Base):
    """``require_zero_data_retention`` refuses every source not declared zero data retention,
    including every configured instance, which cannot be declared at all.
    """

    __tablename__ = "workspace_provider_policies"
    __audit_scope__: ClassVar[tuple[ScopeKind, str]] = ("workspace", "workspace_id")
    __audited__: ClassVar[tuple[str, ...]] = ("require_zero_data_retention", "allowed_data_locations")

    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="CASCADE"), primary_key=True
    )
    require_zero_data_retention: Mapped[bool] = mapped_column(default=False, server_default=false())
    # An undeclared region never matches a list. SQL NULL rather than JSON null when cleared, so the
    # cache query filters it out.
    allowed_data_locations: Mapped[list[str] | None] = mapped_column(JSON(none_as_null=True), default=None)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), default=None, onupdate=lambda: datetime.now(UTC)
    )


class ProviderFilterLists:
    """Provider names (a region folded to its provider) and model makers as the catalog names them.
    An empty list is stored as SQL NULL: null allows every name, or blocks none.
    """

    # Recorded on the request's span when they change (core/change_audit.py).
    __audited__: ClassVar[tuple[str, ...]] = (
        "allowed_providers",
        "blocked_providers",
        "allowed_vendors",
        "blocked_vendors",
    )

    allowed_providers: Mapped[list[str] | None] = mapped_column(JSON(none_as_null=True), default=None)
    blocked_providers: Mapped[list[str] | None] = mapped_column(JSON(none_as_null=True), default=None)
    allowed_vendors: Mapped[list[str] | None] = mapped_column(JSON(none_as_null=True), default=None)
    blocked_vendors: Mapped[list[str] | None] = mapped_column(JSON(none_as_null=True), default=None)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), default=None, onupdate=lambda: datetime.now(UTC)
    )


class OrganizationProviderFilters(ProviderFilterLists, Base):
    """What one organization allows and blocks for every workspace in it."""

    __tablename__ = "organization_provider_filters"
    __audit_scope__: ClassVar[tuple[ScopeKind, str]] = ("organization", "organization_id")

    organization_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("organization.id", ondelete="CASCADE"), primary_key=True
    )


class WorkspaceProviderFilters(ProviderFilterLists, Base):
    """What one workspace allows and blocks, on top of its organization's lists. It can only narrow."""

    __tablename__ = "workspace_provider_filters"
    __audit_scope__: ClassVar[tuple[ScopeKind, str]] = ("workspace", "workspace_id")

    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="CASCADE"), primary_key=True
    )


PLATFORM_CONNECT_ROW_ID = 1

PlatformConnectState = Literal["pending", "connected", "expired", "denied"]
PLATFORM_CONNECT_PENDING: PlatformConnectState = "pending"
PLATFORM_CONNECT_CONNECTED: PlatformConnectState = "connected"
PLATFORM_CONNECT_EXPIRED: PlatformConnectState = "expired"
PLATFORM_CONNECT_DENIED: PlatformConnectState = "denied"


class PlatformConnectAttempt(Base):
    """``attempt_id`` changes with each start and every write names it, so an answer for a canceled
    or replaced attempt lands nowhere; ``next_poll_at`` doubles as the claim.
    """

    __tablename__ = "platform_connect_attempts"
    __table_args__ = (
        CheckConstraint(f"id = {PLATFORM_CONNECT_ROW_ID}", name="ck_platform_connect_attempts_one_row"),
        CheckConstraint(
            "status IN ('pending', 'connected', 'expired', 'denied')", name="ck_platform_connect_attempts_status"
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=PLATFORM_CONNECT_ROW_ID)
    attempt_id: Mapped[uuid.UUID] = mapped_column(Uuid, default=uuid.uuid4)
    status: Mapped[str] = mapped_column(String(16))
    encrypted_device_code: Mapped[str | None] = mapped_column(default=None)
    user_code: Mapped[str] = mapped_column(String(64))
    verification_uri_complete: Mapped[str] = mapped_column(String(2048))
    expires_at: Mapped[datetime] = mapped_column(UtcDateTime())
    interval_seconds: Mapped[int] = mapped_column(Integer)
    next_poll_at: Mapped[datetime] = mapped_column(UtcDateTime())
    organization_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("organization.id", ondelete="CASCADE"), index=True, default=None
    )
    updated_at: Mapped[datetime] = mapped_column(
        UtcDateTime(), default=lambda: datetime.now(UTC), onupdate=lambda: datetime.now(UTC)
    )
