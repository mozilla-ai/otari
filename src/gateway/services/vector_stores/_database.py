import asyncio
import hashlib
import uuid
import weakref
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import SplitResult, urlsplit, urlunsplit

import httpx

from any_vector import (
    AnyVector,
    AnyVectorError,
    AuthenticationError,
    CapabilityNotSupportedError,
    DimensionMismatchError,
    DistanceMismatchError,
    MissingSettingError,
    NotFoundError,
    ProviderError,
    ProviderTimeoutError,
    WriteNotConfirmedError,
)
from any_vector.postgres import DEFAULT_PORT, PostgresAddress, PostgresPools
from gateway.core.config import GatewayConfig
from gateway.exceptions.shared_exceptions import SecretBoxUnavailableTenancyError
from gateway.exceptions.vector_stores_exceptions import (
    NoVectorDatabaseError,
    VectorDatabaseUnavailableError,
    WorkspacePostgresDisabledError,
)
from gateway.log_config import logger
from gateway.models.vector_stores import VectorDatabaseConnection, VectorStore, VectorStoreRemovalDatabase
from gateway.services.providers import OwnedEndpointTransport
from gateway.services.secret_box import (
    SecretBoxUnavailableError,
    SecretDecryptionError,
    decrypt_secret,
    encrypt_secret,
)
from gateway.services.web_retrieval_network import NoCookieJar, RetrievalTargetError, validate_retrieval_target

SECRET_LABEL = "vector database keys"

# Starts the name of what Otari makes in a customer's account beside collections, such as a Pinecone index. Fixed:
# another value would hide the collections in the ones already made.
DATABASE_LABEL = "otari"

# The chunk metadata keys Otari writes and filters on: the file, and the generation that wrote the chunk.
FILE_ID_KEY = "file_id"
GENERATION_KEY = "ingestion_id"

# httpx applies this to each phase of a request separately, and any-vector sends it as each
# request's timeout, so it bounds no request whole.
TIMEOUT_SECONDS = 30.0

# A minute, since dropping the collection of a large store can take longer than half that.
OPERATION_SECONDS = 60.0

# The close has its own limit, apart from the operation's deadline, which it would otherwise run
# past.
CLOSE_SECONDS = 5.0

# Cleanup after a failed create runs on its own budget so it neither inherits a spent deadline nor
# holds the failing request long.
CLEANUP_SECONDS = 20.0


class OwnedDatabaseTransport(OwnedEndpointTransport):
    """Vector database REST APIs write with PUT (Qdrant's does), which the transport other tenant
    endpoints share does not admit.
    """

    allowed_methods = frozenset({"GET", "POST", "PUT", "DELETE"})


type _PerLoop[C: (httpx.AsyncClient, PostgresPools)] = weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, C]

# One client per event loop: a client's connections belong to the loop that opened them.
_clients: _PerLoop[httpx.AsyncClient] = weakref.WeakKeyDictionary()
_pools: _PerLoop[PostgresPools] = weakref.WeakKeyDictionary()
# Apart from the tenants': the deployment's own database may be on a private address.
_operator_clients: _PerLoop[httpx.AsyncClient] = weakref.WeakKeyDictionary()
_operator_pools: _PerLoop[PostgresPools] = weakref.WeakKeyDictionary()

# Every workspace on the deployment's database shares its connections, where each connected one has its own few.
_OPERATOR_CONNECTIONS = 10

# What the calls to every workspace's PostgreSQL database may hold together, some 200 searches of 50 usual chunks. As
# Python objects it can take several times this.
_ROW_BYTES = 32 * 1024 * 1024


def _new_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=OwnedDatabaseTransport(), follow_redirects=False, timeout=TIMEOUT_SECONDS, cookies=NoCookieJar()
    )


def _new_operator_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(follow_redirects=False, timeout=TIMEOUT_SECONDS, cookies=NoCookieJar())


async def public_addresses(host: str, port: int) -> list[str]:
    """The addresses of ``host``, all of them public.

    Raises:
        RetrievalTargetError: it has none, or one that is not.
    """
    named = f"[{host}]" if ":" in host else host
    return [str(address) for address in (await validate_retrieval_target(f"https://{named}:{port}/")).addresses]


async def _dialable(host: str, port: int) -> list[str]:
    try:
        return await public_addresses(host, port)
    except RetrievalTargetError:
        raise ConnectionError("the host may not be dialed") from None


def _new_pools() -> PostgresPools:
    return PostgresPools(resolve=_dialable, verified_only=True, max_row_bytes=_ROW_BYTES)


def _new_operator_pools() -> PostgresPools:
    return PostgresPools(max_connections=_OPERATOR_CONNECTIONS)


def _shared[C: (httpx.AsyncClient, PostgresPools)](clients: _PerLoop[C], new_client: Callable[[], C]) -> C:
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return new_client()
    client = clients.get(loop)
    if client is None or client.is_closed:
        client = new_client()
        clients[loop] = client
    return client


def owned_database_client() -> httpx.AsyncClient:
    return _shared(_clients, _new_client)


def operator_database_client() -> httpx.AsyncClient:
    return _shared(_operator_clients, _new_operator_client)


def owned_database_pools() -> PostgresPools:
    return _shared(_pools, _new_pools)


def operator_database_pools() -> PostgresPools:
    return _shared(_operator_pools, _new_operator_pools)


async def close_database_clients() -> None:
    clients = [*_clients.values(), *_operator_clients.values()]
    _clients.clear()
    _operator_clients.clear()
    for client in clients:
        if not client.is_closed:
            await client.aclose()
    pools = [*_pools.values(), *_operator_pools.values()]
    _pools.clear()
    _operator_pools.clear()
    for pool in pools:
        await pool.aclose()


@dataclass(frozen=True)
class ResolvedDatabase:
    """``tenant_chosen`` is true for a workspace's connection, dialed only through the pinned
    public-only client; the operator's database may be private.
    """

    provider: str
    api_base: str
    api_key: str | None
    tenant_chosen: bool
    connection_id: uuid.UUID | None = None
    capabilities: tuple[str, ...] | None = None
    operator_identity: str | None = None
    operator_address_identity: str | None = None
    ca_certificate: str | None = None
    region: str | None = None

    def __repr__(self) -> str:
        # The key, the address and the certificate stay out of any log line that prints this.
        return f"ResolvedDatabase(provider={self.provider!r}, tenant_chosen={self.tenant_chosen})"


_DEFAULT_PORTS = {"http": 80, "https": 443}
_POSTGRES_SCHEMES = ("postgresql", "postgres")


def is_postgres_address(api_base: str) -> bool:
    return api_base.strip().partition(":")[0].lower() in _POSTGRES_SCHEMES


def speaks_postgres(provider: str) -> bool:
    if provider not in AnyVector.get_supported_providers():
        return False
    return AnyVector.get_provider_metadata(provider).transport == "postgres"


def _normalized_host(parts: SplitResult) -> str:
    host = (parts.hostname or "").lower()
    return f"[{host}]" if ":" in host else host


def operator_identity(provider: str, api_base: str, name: str | None = None) -> str:
    """With ``name`` the identity is the name alone; without it, a digest of the address without user
    info, so rotating a key keeps it. Neither tells when an address points at another server.
    """
    if name is not None:
        return f"{provider}:name={name}"
    if is_postgres_address(api_base):
        return f"{provider}:{hashlib.sha256(without_secrets(api_base).encode()).hexdigest()[:32]}"
    parts = urlsplit(api_base.strip())
    # An IPv6 address keeps its brackets, or [::1]:6333 and [::1:6333] would read alike.
    host = _normalized_host(parts)
    netloc = host if parts.port is None else f"{host}:{parts.port}"
    address = urlunsplit((parts.scheme.lower(), netloc, parts.path.rstrip("/"), "", ""))
    return f"{provider}:{hashlib.sha256(address.encode()).hexdigest()[:32]}"


def without_secrets(api_base: str) -> str:
    """Where the chunks are: for PostgreSQL the server, database and schema, whoever signs in."""
    if is_postgres_address(api_base):
        return PostgresAddress.split(api_base)[0].location
    parts = urlsplit(api_base)
    netloc = parts.netloc.rpartition("@")[2]
    return urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def comparable_address(api_base: str) -> str:
    """One form for the spellings of an address that lead to the same server: its host in lower case, with no
    trailing slash and no port that its scheme implies. Every database of a PostgreSQL server compares as that server.
    """
    parts = urlsplit(api_base.strip())
    try:
        port = parts.port
    except ValueError:
        return api_base
    host = _normalized_host(parts)
    scheme = parts.scheme.lower()
    if scheme in _POSTGRES_SCHEMES:
        return f"postgresql://{host}:{port or DEFAULT_PORT}"
    netloc = host if port is None or port == _DEFAULT_PORTS.get(scheme) else f"{host}:{port}"
    return urlunsplit((scheme, netloc, parts.path.rstrip("/"), "", ""))


def fixed_address(provider: str) -> str | None:
    """The one address every customer of a hosted provider shares, where only the key tells two of them apart."""
    return AnyVector.get_provider_metadata(provider).default_api_base


def same_database(one: ResolvedDatabase, other: ResolvedDatabase) -> bool:
    """Whether what is written through one is found through the other. A new key for the same account of a hosted
    provider cannot be told from another account's, so it reads as another database.
    """
    if (one.provider, one.api_base) != (other.provider, other.api_base):
        return False
    return fixed_address(one.provider) is None or one.api_key == other.api_key


def operator_address(config: GatewayConfig) -> tuple[str, str] | None:
    provider = config.vector_store_database_provider
    if provider is None:
        return None
    url = config.vector_store_database_url or fixed_address(provider)
    return None if not url else (provider, url)


def operator_database(config: GatewayConfig) -> ResolvedDatabase:
    address = operator_address(config)
    if address is None:
        raise NoVectorDatabaseError
    provider, url = address
    identity = operator_identity(provider, url, config.vector_store_database_name)
    api_base, api_key = url, config.vector_store_database_api_key
    if speaks_postgres(provider):
        postgres, password = PostgresAddress.split(url)
        api_base, api_key = str(postgres), password or api_key
    return ResolvedDatabase(
        provider=provider,
        api_base=api_base,
        api_key=api_key,
        tenant_chosen=False,
        operator_identity=identity,
        # A hosted provider's address says nothing of whose database it is.
        operator_address_identity=identity if fixed_address(provider) else operator_identity(provider, url),
        region=config.vector_store_database_region,
    )


def _decrypted(encrypted_api_key: str | None) -> str | None:
    if encrypted_api_key is None:
        return None
    try:
        return decrypt_secret(encrypted_api_key)
    except SecretBoxUnavailableError:
        raise SecretBoxUnavailableTenancyError(SECRET_LABEL) from None
    except SecretDecryptionError:
        raise VectorDatabaseUnavailableError("the stored key could not be decrypted") from None


def check_workspace_provider(config: GatewayConfig, provider: str) -> None:
    """
    Raises:
        WorkspacePostgresDisabledError: a workspace may not use a database of this provider on this deployment.
    """
    if speaks_postgres(provider) and not config.vector_store_workspace_postgres_enabled:
        raise WorkspacePostgresDisabledError


def kept_values(database: ResolvedDatabase) -> dict[str, Any]:
    """What a kept copy of a connection's database holds, read back by ``kept_database``."""
    return {
        "connection_id": database.connection_id,
        "provider": database.provider,
        "api_base": database.api_base,
        "encrypted_api_key": None if database.api_key is None else encrypt_secret(database.api_key),
        "ca_certificate": database.ca_certificate,
    }


def kept_database(config: GatewayConfig, kept: VectorStoreRemovalDatabase) -> ResolvedDatabase:
    """A deleted or re-pointed connection's database, dialed as the connection was."""
    check_workspace_provider(config, kept.provider)
    return ResolvedDatabase(
        provider=kept.provider,
        api_base=kept.api_base,
        api_key=_decrypted(kept.encrypted_api_key),
        tenant_chosen=True,
        connection_id=kept.connection_id,
        ca_certificate=kept.ca_certificate,
        capabilities=None if kept.capabilities is None else tuple(kept.capabilities),
    )


def tenant_database(
    config: GatewayConfig, connection: VectorDatabaseConnection, *, use_recorded_capabilities: bool
) -> ResolvedDatabase:
    check_workspace_provider(config, connection.provider)
    api_key = _decrypted(connection.encrypted_api_key)
    capabilities = None
    if use_recorded_capabilities and connection.last_probe_ok and connection.capabilities is not None:
        capabilities = tuple(connection.capabilities)
    return ResolvedDatabase(
        provider=connection.provider,
        api_base=connection.api_base,
        api_key=api_key,
        tenant_chosen=True,
        connection_id=connection.id,
        ca_certificate=connection.ca_certificate,
        capabilities=capabilities,
        region=connection.region,
    )


def database_of_store(
    config: GatewayConfig, store: VectorStore, connection: VectorDatabaseConnection | None
) -> ResolvedDatabase:
    """The database ``store`` was created on: ``connection``, the row it names, or the operator's when it names none.

    Raises:
        VectorDatabaseUnavailableError: it is no longer configured or allowed, is another database now, or its key
            cannot be read.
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
        return tenant_database(config, connection, use_recorded_capabilities=True)
    except SecretBoxUnavailableTenancyError:
        raise VectorDatabaseUnavailableError("the deployment cannot open the stored key") from None


def region_of(database: ResolvedDatabase) -> str | None:
    """Where a collection made now goes, None at a provider without regions."""
    return database.region or AnyVector.get_provider_metadata(database.provider).default_region


class VectorDatabaseOpener(Protocol):
    """The caller closes the client it gets."""

    def open(self, database: ResolvedDatabase) -> AnyVector: ...


class AnyVectorDatabases:
    def open(self, database: ResolvedDatabase) -> AnyVector:
        """Closing it leaves the shared client open: any-vector never closes a given one."""
        client: httpx.AsyncClient | PostgresPools
        if speaks_postgres(database.provider):
            client = owned_database_pools() if database.tenant_chosen else operator_database_pools()
        else:
            client = owned_database_client() if database.tenant_chosen else operator_database_client()
        return AnyVector.create(
            database.provider,
            api_base=database.api_base,
            api_key=database.api_key,
            client=client,
            capabilities=database.capabilities,
            ca_certificate=database.ca_certificate,
            timeout=TIMEOUT_SECONDS,
            region=database.region,
            label=DATABASE_LABEL,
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
    """The client's close runs on its own short limit after the operation ends and is abandoned with
    a log line if it stalls.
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


# Failures only the owner of the database's account can end.
ACCOUNT_FAILURES = {
    "index_limit_reached": "the account has reached its plan's limit on indexes",
    "namespace_limit_reached": "the account has reached its plan's limit on namespaces in an index",
    "index_creation_refused": "the key may not create indexes",
    "region_refused": "the account cannot create an index in the connection's region",
    "index_conflict": "the account has an index of the name Otari uses with another shape",
    "index_preparation_failed": "an index Otari uses could not be prepared and has to be deleted in the account",
    "index_unreadable": "the account has an index of Otari's that this version cannot read",
    "quota_exceeded": "the account has reached a limit of its plan",
    "payment_required": "the account has a billing problem",
}
_REASONS = {
    **ACCOUNT_FAILURES,
    "index_not_ready": "the database is still preparing an index",
    "busy": "too much is being read from vector databases at once; try again shortly",
    "certificate_refused": "the database's certificate could not be verified",
    "database_not_found": "the server has no database of that name",
    "extension_missing": "the database does not have the pgvector extension",
    "extension_too_old": "the database's pgvector extension is older than 0.8.0",
    "permission_denied": "the database user lacks a permission it needs",
    "read_only": "the database is read-only",
    "reply_too_large": "the database sent more than one request may bring back",
}


def failure_reason(exc: AnyVectorError | ValueError | TimeoutError) -> str:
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
        return _REASONS.get(exc.tag) or f"database error: {exc.tag}"
    if isinstance(exc, ValueError | MissingSettingError):
        return "the connection settings were refused"
    return "database error"


def failure_tag(exc: AnyVectorError | ValueError | TimeoutError) -> str:
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, AuthenticationError):
        return "authentication"
    if isinstance(exc, ProviderTimeoutError):
        return "timeout"
    if isinstance(exc, ProviderError):
        return exc.tag[:64]
    if isinstance(exc, ValueError | MissingSettingError):
        return "invalid_settings"
    return type(exc).__name__[:64]
