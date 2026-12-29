"""``config.providers`` stays disjoint from these tables: an ``instance:model`` selector matching
one never consults them.
"""

import uuid
from datetime import datetime
from typing import ClassVar

from sqlalchemy import CheckConstraint, ForeignKeyConstraint, Index, UniqueConstraint, false, text, true
from sqlmodel import Field

from gateway.core.change_audit import AuditScope, ScopeKind
from gateway.models.base import CreatedAtMixin, PrimaryKeyMixin, UpdatedAtMixin, _timestamp_field
from gateway.types.endpoint_auth import EndpointAuth

# The AWS IAM shape requires ``aws_access_key_id`` and ``aws_secret_access_key`` in ``client_args``,
# stored encrypted and masked by entry name.


_ENDPOINT_AUTH_ALL_OR_NONE = (
    "(endpoint_auth_method IS NULL"
    " AND endpoint_auth_header_name IS NULL"
    " AND encrypted_endpoint_auth_secret IS NULL"
    " AND endpoint_auth_last4 IS NULL"
    " AND endpoint_auth_expires_at IS NULL)"
    " OR (endpoint_auth_method IS NOT NULL"
    " AND endpoint_auth_header_name IS NOT NULL"
    " AND encrypted_endpoint_auth_secret IS NOT NULL"
    " AND endpoint_auth_last4 IS NOT NULL"
    " AND endpoint_auth_expires_at IS NOT NULL)"
)


class OrgProviderKey(PrimaryKeyMixin, CreatedAtMixin, UpdatedAtMixin, table=True):
    __tablename__ = "org_provider_keys"
    __audit_scope__: ClassVar[tuple[ScopeKind, str]] = ("organization", "organization_id")
    __audited__: ClassVar[tuple[str, ...]] = (
        "provider",
        "name",
        "slug",
        "endpoint_auth_method",
        "endpoint_auth_header_name",
        "endpoint_auth_expires_at",
        "archived_at",
        "is_org_default",
        "zero_data_retention",
    )
    __audited_secrets__: ClassVar[tuple[str, ...]] = (
        "encrypted_api_key",
        "encrypted_client_args",
        "encrypted_endpoint_auth_secret",
    )
    __audited_urls__: ClassVar[tuple[str, ...]] = ("api_base",)
    __table_args__ = (
        UniqueConstraint("organization_id", "provider", "name", name="uq_org_provider_keys_org_provider_name"),
        # Enforced in the database so concurrent set-default calls have a real arbiter; a key with a
        # slug is addressed by it alone, never a default.
        Index(
            "uq_org_provider_keys_org_default",
            "organization_id",
            "provider",
            unique=True,
            postgresql_where=text("is_org_default AND archived_at IS NULL AND slug IS NULL"),
            sqlite_where=text("is_org_default AND archived_at IS NULL AND slug IS NULL"),
        ),
        # Archived keys included: a slug once handed out keeps naming that key.
        Index(
            "uq_org_provider_keys_org_slug",
            "organization_id",
            "slug",
            unique=True,
            postgresql_where=text("slug IS NOT NULL"),
            sqlite_where=text("slug IS NOT NULL"),
        ),
        # Lets the link tables carry a composite FK, pinning each link to its own organization.
        UniqueConstraint("organization_id", "id", name="uq_org_provider_keys_org_id"),
        # The endpoint credential occupies five columns and means nothing unless every one holds a
        # value.
        CheckConstraint(_ENDPOINT_AUTH_ALL_OR_NONE, name="ck_org_provider_keys_endpoint_auth_all_or_none"),
    )

    organization_id: uuid.UUID = Field(foreign_key="organization.id", ondelete="CASCADE", index=True)
    provider: str = Field(max_length=255)
    name: str = Field(max_length=255)
    # The selector prefix of a key with a custom endpoint (``synthetic`` in ``synthetic:<model>``),
    # set once and never changed.
    slug: str | None = Field(default=None, max_length=64)
    api_base: str | None = Field(default=None, max_length=1024)
    # Fernet ciphertext, so its length is unbounded.
    encrypted_client_args: str | None = Field(default=None)
    encrypted_api_key: str | None = Field(default=None)
    last4: str | None = Field(default=None, max_length=8)
    endpoint_auth_method: str | None = Field(default=None, max_length=32)
    endpoint_auth_header_name: str | None = Field(default=None, max_length=64)
    encrypted_endpoint_auth_secret: str | None = Field(default=None)
    endpoint_auth_last4: str | None = Field(default=None, max_length=8)
    endpoint_auth_expires_at: datetime | None = _timestamp_field(default=None, column_kwargs={})
    # A bare ``datetime`` renders as TIMESTAMP WITHOUT TIME ZONE on PostgreSQL, which asyncpg
    # refuses a timezone-aware value against.
    archived_at: datetime | None = _timestamp_field(default=None, column_kwargs={})
    is_org_default: bool = Field(default=False, nullable=False)
    # A declaration only: shown in the catalog, nothing is enforced on it.
    zero_data_retention: bool = Field(default=False, nullable=False, sa_column_kwargs={"server_default": false()})

    @property
    def endpoint_auth(self) -> EndpointAuth | None:
        """Raises ``UnreadableEndpointAuthError`` when the columns hold a credential this build
        cannot assemble, which is a different state from holding none.
        """
        return EndpointAuth.from_columns(
            method=self.endpoint_auth_method,
            header_name=self.endpoint_auth_header_name,
            encrypted_secret=self.encrypted_endpoint_auth_secret,
            last4=self.endpoint_auth_last4,
            expires_at=self.endpoint_auth_expires_at,
        )

    @property
    def selector_prefix(self) -> str:
        return self.slug or self.provider


class WorkspaceProviderKeyOverride(PrimaryKeyMixin, CreatedAtMixin, UpdatedAtMixin, table=True):
    __tablename__ = "workspace_provider_key_overrides"
    __audit_scope__: ClassVar[AuditScope] = ("organization_workspace", "organization_id", "workspace_id")
    __audited__: ClassVar[tuple[str, ...]] = ("org_provider_key_id", "is_default", "disabled")
    __table_args__ = (
        UniqueConstraint("workspace_id", "org_provider_key_id", name="uq_workspace_provider_key_overrides_ws_key"),
        # Composite so a cross-organization override is a foreign-key violation rather than a
        # persisted row.
        ForeignKeyConstraint(
            ["organization_id", "org_provider_key_id"],
            ["org_provider_keys.organization_id", "org_provider_keys.id"],
            ondelete="CASCADE",
        ),
    )

    workspace_id: uuid.UUID = Field(foreign_key="workspace.id", ondelete="CASCADE", index=True)
    # Denormalized so the composite FK can pin the key's organization.
    organization_id: uuid.UUID
    org_provider_key_id: uuid.UUID = Field(index=True)
    is_default: bool = Field(default=False, nullable=False)
    disabled: bool = Field(default=False, nullable=False)


class WorkspaceProviderModelRestriction(PrimaryKeyMixin, CreatedAtMixin, table=True):
    """No rows for a pair means every model is allowed; this is an allow-list, so adding the first
    row narrows rather than widens.
    """

    __tablename__ = "workspace_provider_model_restrictions"
    __audit_scope__: ClassVar[AuditScope] = ("organization_workspace", "organization_id", "workspace_id")
    __audited__: ClassVar[tuple[str, ...]] = ("org_provider_key_id", "model")
    __table_args__ = (
        UniqueConstraint(
            "workspace_id",
            "org_provider_key_id",
            "model",
            name="uq_workspace_provider_model_restrictions_ws_key_model",
        ),
        ForeignKeyConstraint(
            ["organization_id", "org_provider_key_id"],
            ["org_provider_keys.organization_id", "org_provider_keys.id"],
            ondelete="CASCADE",
        ),
    )

    workspace_id: uuid.UUID = Field(foreign_key="workspace.id", ondelete="CASCADE", index=True)
    # Denormalized so the composite FK can pin the key's organization.
    organization_id: uuid.UUID
    org_provider_key_id: uuid.UUID = Field(index=True)
    model: str = Field(max_length=255)


class OrgProviderKeyModel(PrimaryKeyMixin, CreatedAtMixin, UpdatedAtMixin, table=True):
    """No rows means unnarrowed; present rows narrow to the enabled ones in the catalog and at
    dispatch.
    """

    __tablename__ = "org_provider_key_models"
    __table_args__ = (
        UniqueConstraint("org_provider_key_id", "model", name="uq_org_provider_key_models_key_model"),
        ForeignKeyConstraint(
            ["organization_id", "org_provider_key_id"],
            ["org_provider_keys.organization_id", "org_provider_keys.id"],
            ondelete="CASCADE",
        ),
    )

    # Denormalized so the composite FK can pin the key's organization.
    organization_id: uuid.UUID
    org_provider_key_id: uuid.UUID = Field(index=True)
    model: str = Field(max_length=255)
    # A model nothing prices is offered but not served, so a model the pricing data has not caught
    # up with cannot be billed at nothing.
    enabled: bool = Field(default=True, nullable=False, sa_column_kwargs={"server_default": true()})


__all__ = [
    "OrgProviderKey",
    "OrgProviderKeyModel",
    "WorkspaceProviderKeyOverride",
    "WorkspaceProviderModelRestriction",
]
