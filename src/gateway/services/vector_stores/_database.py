"""How a store reaches the tenant's vector database: which database, through which client, and what failed."""

import uuid
from dataclasses import dataclass
from typing import Protocol

from any_vector import (
    AnyVector,
    AnyVectorError,
    AuthenticationError,
    CapabilityNotSupportedError,
    DimensionMismatchError,
    NotFoundError,
    ProviderError,
    ProviderTimeoutError,
)
from gateway.services.providers import owned_endpoint_http_client


@dataclass(frozen=True)
class ResolvedDatabase:
    """The database one operation talks to.

    ``tenant_chosen`` is true for a workspace's connection, whose address a
    tenant typed and is dialed only through the pinned public-only client, and
    false for the database the operator configured, which may be private.
    ``connection_id`` is the workspace's connection row, None for the operator's.
    ``capabilities`` is what the last connection test found, so a call need not
    ask the server again, or None when nothing was tested.
    """

    provider: str
    api_base: str
    api_key: str | None
    tenant_chosen: bool
    connection_id: uuid.UUID | None = None
    capabilities: tuple[str, ...] | None = None

    def __repr__(self) -> str:
        # The key and the address stay out of any log line that prints this.
        return f"ResolvedDatabase(provider={self.provider!r}, tenant_chosen={self.tenant_chosen})"


class VectorDatabaseOpener(Protocol):
    """Builds the any-vector client for a resolved database. The caller closes what it gets."""

    def open(self, database: ResolvedDatabase) -> AnyVector: ...


class AnyVectorDatabases:
    """The opener the gateway runs with: any-vector, over the pinned client where a tenant chose the address."""

    def open(self, database: ResolvedDatabase) -> AnyVector:
        """Build the client. Closing it leaves the shared pinned client open: any-vector never closes a given one."""
        return AnyVector.create(
            database.provider,
            api_base=database.api_base,
            api_key=database.api_key,
            client=owned_endpoint_http_client() if database.tenant_chosen else None,
            capabilities=database.capabilities,
        )


def failure_reason(exc: AnyVectorError | ValueError) -> str:
    """A short, safe description of why the database call failed: the error's kind or tag, never its text."""
    if isinstance(exc, AuthenticationError):
        return "the database refused the key"
    if isinstance(exc, ProviderTimeoutError):
        return "the database did not answer in time"
    if isinstance(exc, NotFoundError):
        return "the collection was not found"
    if isinstance(exc, DimensionMismatchError):
        return "the collection has another dimension or distance"
    if isinstance(exc, CapabilityNotSupportedError):
        return "the database does not support this call"
    if isinstance(exc, ProviderError):
        return f"database error: {exc.tag}"
    if isinstance(exc, ValueError):
        return "the connection settings were refused"
    return "database error"


def failure_tag(exc: AnyVectorError | ValueError) -> str:
    """The one-word kind of failure a connection test records."""
    if isinstance(exc, AuthenticationError):
        return "authentication"
    if isinstance(exc, ProviderTimeoutError):
        return "timeout"
    if isinstance(exc, ProviderError):
        return exc.tag[:64]
    if isinstance(exc, ValueError):
        return "invalid_settings"
    return type(exc).__name__[:64]
