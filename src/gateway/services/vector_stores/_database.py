"""How a store reaches the tenant's vector database: which database, through which client, and what failed."""

import asyncio
import hashlib
import uuid
import weakref
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlsplit, urlunsplit

import httpx

from any_vector import (
    AnyVector,
    AnyVectorError,
    AuthenticationError,
    CapabilityNotSupportedError,
    DimensionMismatchError,
    DistanceMismatchError,
    NotFoundError,
    ProviderError,
    ProviderTimeoutError,
    WriteNotConfirmedError,
)
from gateway.core.config import GatewayConfig
from gateway.exceptions.shared_exceptions import SecretBoxUnavailableTenancyError
from gateway.exceptions.vector_stores_exceptions import NoVectorDatabaseError, VectorDatabaseUnavailableError
from gateway.log_config import logger
from gateway.models.vector_stores import VectorDatabaseConnection, VectorStore
from gateway.services.providers import OwnedEndpointTransport
from gateway.services.secret_box import SecretBoxUnavailableError, SecretDecryptionError, decrypt_secret
from gateway.services.web_retrieval_network import NoCookieJar

# What the secret box's refusal names when it cannot decrypt a connection's key.
SECRET_LABEL = "vector database keys"

# Seconds httpx allows each phase of one database request: connecting, waiting for a pooled connection, and each
# read and write, each on its own. any-vector sends this as each request's timeout, which replaces the client's
# own, so the client is built with the same single value rather than a split one. It bounds no request whole.
TIMEOUT_SECONDS = 30.0

# Seconds one gateway operation on the database may take in all, however many requests it makes: the deadline the
# service puts around each one. Its client's close has a limit of its own, CLOSE_SECONDS, after it. A minute,
# since dropping the collection of a large store can take longer than half that.
OPERATION_SECONDS = 60.0

# Seconds closing a database client may take once its operation has ended, timed out included, before the close
# is abandoned. Apart from the operation's deadline, which the close would otherwise run past unbounded.
CLOSE_SECONDS = 5.0

# Seconds the cleanup after a failed create may take, on its own budget, so it neither inherits a spent deadline
# nor holds the failing request long.
CLEANUP_SECONDS = 20.0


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
        transport=OwnedDatabaseTransport(), follow_redirects=False, timeout=TIMEOUT_SECONDS, cookies=NoCookieJar()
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


async def close_database_clients() -> None:
    """Close the pinned clients, at shutdown, so a lifespan started again on the same loop builds a new one."""
    clients = list(_clients.values())
    _clients.clear()
    for client in clients:
        if not client.is_closed:
            await client.aclose()


@dataclass(frozen=True)
class ResolvedDatabase:
    """The database one operation talks to.

    ``tenant_chosen`` is true for a workspace's connection, whose address a
    tenant typed and is dialed only through the pinned public-only client, and
    false for the database the operator configured, which may be private.
    ``connection_id`` is the workspace's connection row, None for the operator's.
    ``capabilities`` is what the last connection test found, so a call need not
    ask the server again, or None when nothing was tested. ``operator_identity``
    names the operator's database without its key (see :func:`operator_identity`),
    and ``operator_address_identity`` is the one its address alone gives, which a
    store recorded before the operator named the database; both None for a
    workspace's.
    """

    provider: str
    api_base: str
    api_key: str | None
    tenant_chosen: bool
    connection_id: uuid.UUID | None = None
    capabilities: tuple[str, ...] | None = None
    operator_identity: str | None = None
    operator_address_identity: str | None = None

    def __repr__(self) -> str:
        # The key and the address stay out of any log line that prints this.
        return f"ResolvedDatabase(provider={self.provider!r}, tenant_chosen={self.tenant_chosen})"


def operator_identity(provider: str, api_base: str, name: str | None = None) -> str:
    """The operator's database as a store records it: the provider, and its name or else its address.

    With ``name`` (``vector_store_database_name``), the name alone, so the
    address may change freely. Without it, a digest of the address, read
    without its user info, query or fragment and with its scheme and host in
    lower case and no trailing slash, so rotating a key (in the setting or in
    the URL) keeps the identity while another address changes it. A digest, so
    the operator's address is not copied onto every tenant's store row.
    Neither can tell when the same address is pointed at another server.
    """
    if name is not None:
        return f"{provider}:name={name}"
    parts = urlsplit(api_base.strip())
    host = (parts.hostname or "").lower()
    if ":" in host:
        # An IPv6 address keeps its brackets, or [::1]:6333 and [::1:6333] would read alike.
        host = f"[{host}]"
    netloc = host if parts.port is None else f"{host}:{parts.port}"
    address = urlunsplit((parts.scheme.lower(), netloc, parts.path.rstrip("/"), "", ""))
    return f"{provider}:{hashlib.sha256(address.encode()).hexdigest()[:32]}"


def operator_database(config: GatewayConfig) -> ResolvedDatabase:
    """The database the operator configured for workspaces without their own.

    Raises:
        NoVectorDatabaseError: the operator configured none.
    """
    if config.vector_store_database_provider is None or not config.vector_store_database_url:
        raise NoVectorDatabaseError
    provider, url = config.vector_store_database_provider, config.vector_store_database_url
    return ResolvedDatabase(
        provider=provider,
        api_base=url,
        api_key=config.vector_store_database_api_key,
        tenant_chosen=False,
        operator_identity=operator_identity(provider, url, config.vector_store_database_name),
        operator_address_identity=operator_identity(provider, url),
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


def database_of_store(
    config: GatewayConfig, store: VectorStore, connection: VectorDatabaseConnection | None
) -> ResolvedDatabase:
    """The database ``store`` was created on: ``connection``, the row it names, or the operator's when it names none.

    Raises:
        VectorDatabaseUnavailableError: it is no longer configured, is another database now, or its key cannot be read.
    """
    if store.connection_id is None:
        try:
            database = operator_database(config)
        except NoVectorDatabaseError:
            # A store that exists is not being created: its database is unavailable, and nothing changes.
            raise VectorDatabaseUnavailableError("the deployment's vector database is no longer configured") from None
        if store.operator_database in (database.operator_identity, database.operator_address_identity):
            return database
        raise VectorDatabaseUnavailableError(
            "the deployment's vector database has changed since this store was created"
        )
    if connection is None:  # pragma: no cover - RESTRICT keeps a store's connection while the store exists
        raise NoVectorDatabaseError
    try:
        return tenant_database(connection, use_recorded_capabilities=True)
    except SecretBoxUnavailableTenancyError:
        raise VectorDatabaseUnavailableError("the deployment cannot open the stored key") from None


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
            timeout=TIMEOUT_SECONDS,
        )


@asynccontextmanager
async def opened(
    databases: VectorDatabaseOpener,
    database: ResolvedDatabase,
    *,
    deadline: float | None = None,
    ends: float | None = None,
    close_within: float | None = None,
) -> AsyncIterator[AnyVector]:
    """A client of ``database`` for one operation, which must end within ``deadline`` seconds or by ``ends``.

    The client's close is not inside that deadline: it runs once the
    operation has ended, however it ended, on a short limit of its own
    (``close_within``, else ``CLOSE_SECONDS``), and is abandoned with a log
    line if it stalls, so a stuck teardown never holds its caller past the
    deadline by more than that limit.
    """
    if ends is None:
        ends = asyncio.get_running_loop().time() + (OPERATION_SECONDS if deadline is None else deadline)
    client = databases.open(database)
    try:
        async with asyncio.timeout_at(ends):
            yield client
    finally:
        try:
            async with asyncio.timeout(CLOSE_SECONDS if close_within is None else close_within):
                await client.aclose()
        except TimeoutError:
            logger.warning("A vector database client did not close in time and was abandoned")


def failure_reason(exc: AnyVectorError | ValueError | TimeoutError) -> str:
    """A short, safe description of why the database call failed: the error's kind or tag, never its text."""
    if isinstance(exc, TimeoutError):
        return "the database did not answer in time"
    if isinstance(exc, AuthenticationError):
        return "the database refused the key"
    if isinstance(exc, ProviderTimeoutError):
        return "the database did not answer in time"
    if isinstance(exc, NotFoundError):
        return "the collection was not found"
    if isinstance(exc, DimensionMismatchError):
        return "the collection has another dimension"
    if isinstance(exc, DistanceMismatchError):
        return "the collection has another distance"
    if isinstance(exc, WriteNotConfirmedError):
        return "the database did not confirm the write"
    if isinstance(exc, CapabilityNotSupportedError):
        return "the database does not support this call"
    if isinstance(exc, ProviderError):
        return f"database error: {exc.tag}"
    if isinstance(exc, ValueError):
        return "the connection settings were refused"
    return "database error"


def failure_tag(exc: AnyVectorError | ValueError | TimeoutError) -> str:
    """The one-word kind of failure a connection test records."""
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, AuthenticationError):
        return "authentication"
    if isinstance(exc, ProviderTimeoutError):
        return "timeout"
    if isinstance(exc, ProviderError):
        return exc.tag[:64]
    if isinstance(exc, ValueError):
        return "invalid_settings"
    return type(exc).__name__[:64]
