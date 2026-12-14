"""How a store reaches the tenant's vector database: which database, through which client, and what failed."""

import asyncio
import uuid
import weakref
from dataclasses import dataclass
from typing import Protocol

import httpx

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
from gateway.core.config import GatewayConfig
from gateway.exceptions.shared_exceptions import SecretBoxUnavailableTenancyError
from gateway.exceptions.vector_stores_exceptions import NoVectorDatabaseError, VectorDatabaseUnavailableError
from gateway.models.vector_stores import VectorDatabaseConnection
from gateway.services.providers import OwnedEndpointTransport
from gateway.services.secret_box import SecretBoxUnavailableError, SecretDecryptionError, decrypt_secret
from gateway.services.web_retrieval_network import NoCookieJar

# What the secret box's refusal names when it cannot decrypt a connection's key.
SECRET_LABEL = "vector database keys"

# any-vector's own default for one database call.
_TIMEOUT = httpx.Timeout(30.0, connect=5.0, pool=10.0)


class OwnedDatabaseTransport(OwnedEndpointTransport):
    """The pinned, public-only transport, also admitting PUT.

    A vector database's REST API creates collections and indexes and writes
    points with PUT (Qdrant's does), which the transport other tenant endpoints
    share does not admit. Only the clients built here take this one.
    """

    allowed_methods = frozenset({"GET", "POST", "PUT", "DELETE"})


# One client per event loop: an httpx client's connections belong to the loop that opened them.
_clients: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient]" = weakref.WeakKeyDictionary()


def _new_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=OwnedDatabaseTransport(), follow_redirects=False, timeout=_TIMEOUT, cookies=NoCookieJar()
    )


def owned_database_client() -> httpx.AsyncClient:
    """The pinned client a tenant's vector database is dialed through, shared per event loop."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return _new_client()
    client = _clients.get(loop)
    if client is None or client.is_closed:
        client = _new_client()
        _clients[loop] = client
    return client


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


def operator_database(config: GatewayConfig) -> ResolvedDatabase:
    """The database the operator configured for workspaces without their own.

    Raises:
        NoVectorDatabaseError: the operator configured none.
    """
    if config.vector_store_database_provider is None or not config.vector_store_database_url:
        raise NoVectorDatabaseError
    return ResolvedDatabase(
        provider=config.vector_store_database_provider,
        api_base=config.vector_store_database_url,
        api_key=config.vector_store_database_api_key,
        tenant_chosen=False,
    )


def tenant_database(connection: VectorDatabaseConnection, *, use_recorded_capabilities: bool) -> ResolvedDatabase:
    """A workspace's own database, its key decrypted for this call.

    Raises:
        SecretBoxUnavailableTenancyError: no secret key is configured to decrypt it with.
        VectorDatabaseUnavailableError: the stored key does not decrypt.
    """
    api_key = None
    if connection.encrypted_api_key is not None:
        try:
            api_key = decrypt_secret(connection.encrypted_api_key)
        except SecretBoxUnavailableError:
            raise SecretBoxUnavailableTenancyError(SECRET_LABEL) from None
        except SecretDecryptionError:
            raise VectorDatabaseUnavailableError("the stored key could not be decrypted") from None
    capabilities = None
    if use_recorded_capabilities and connection.last_probe_ok and connection.capabilities is not None:
        capabilities = tuple(connection.capabilities)
    return ResolvedDatabase(
        provider=connection.provider,
        api_base=connection.api_base,
        api_key=api_key,
        tenant_chosen=True,
        connection_id=connection.id,
        capabilities=capabilities,
    )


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
            client=owned_database_client() if database.tenant_chosen else None,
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
