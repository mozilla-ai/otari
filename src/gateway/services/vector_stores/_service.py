"""Calls to a tenant's database run outside Unit of Work blocks. A delete drops Otari's rows at once and leaves
what it wrote in that database to the removal workers.
"""

import asyncio
import uuid
from collections.abc import Awaitable, Callable, Collection, Iterator
from contextlib import AbstractAsyncContextManager, contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from itertools import batched
from typing import Any, ClassVar, Literal, Protocol
from urllib.parse import urlsplit

from any_vector import (
    AnyVector,
    AnyVectorError,
    DimensionMismatchError,
    DistanceMismatchError,
    NotFoundError,
)
from any_vector.postgres import PostgresAddress, check_ca_certificate
from gateway.core.config import GatewayConfig
from gateway.core.settings.vector_stores import hosted_provider_at
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.organizations_exceptions import WorkspaceNotFoundError
from gateway.exceptions.shared_exceptions import SecretBoxUnavailableTenancyError
from gateway.exceptions.vector_stores_exceptions import (
    CallerKeyGoneError,
    ConnectionChangedError,
    ConnectionChangeRefusedError,
    ConnectionInUseError,
    ConnectionMovedMeanwhileError,
    ConnectionNotSavedError,
    EmbeddingModelChangeRefusedError,
    EmbeddingModelRequiredError,
    FileReadingRequiredError,
    ForgottenVectorStoreNotFoundError,
    InferenceRequiredError,
    NoVectorDatabaseError,
    OthersFilesBlockPrivateError,
    PrivateStoreOwnerRequiredError,
    SharedDatabaseForgetRefusedError,
    VectorDatabaseConnectionNotFoundError,
    VectorDatabaseSettingRefusedError,
    VectorDatabaseUnavailableError,
    VectorStoreBeingRemovedError,
    VectorStoreFileAlreadyAttachedError,
    VectorStoreFileNotFoundError,
    VectorStoreNotFoundError,
    VectorStoresDisabledError,
    VisibilityChangeRefusedError,
    WorkspacePostgresDisabledError,
)
from gateway.log_config import logger
from gateway.models.tenancy import User, Workspace
from gateway.models.vector_stores import (
    VectorDatabaseConnection,
    VectorStore,
    VectorStoreFile,
    VectorStoreFileStatus,
    VectorStoreJobKind,
    VectorStoreJobStatus,
    VectorStoreVisibility,
    collection_name_for,
    new_vector_store_id,
)
from gateway.repositories.vector_stores import (
    CallerGone,
    ConnectionAlreadyStored,
    FileAlreadyAttached,
    FileTally,
    PageCut,
    StoreAudience,
    StoreGone,
    VectorStoreRepositories,
    WorkspaceGone,
)
from gateway.schemas.vector_stores import (
    MAX_API_BASE_CHARS,
    ExpiresAfter,
    FileCounts,
    ForgottenVectorStoreList,
    ForgottenVectorStorePublic,
    ManagedVectorStore,
    ManagedVectorStoreList,
    VectorDatabaseConnectionPublic,
    VectorDatabaseConnectionUpdate,
    VectorDatabaseConnectionWrite,
    VectorStoreCreateRequest,
    VectorStoreDeleted,
    VectorStoreFileCreateRequest,
    VectorStoreFileDeleted,
    VectorStoreFileList,
    VectorStoreFileObject,
    VectorStoreFileUpdateRequest,
    VectorStoreList,
    VectorStoreObject,
    VectorStoreUpdateRequest,
    resolved_chunking,
)
from gateway.services.files import FileScope, could_name_a_file
from gateway.services.secret_box import SecretBoxUnavailableError, encrypt_secret
from gateway.services.vector_stores._database import (
    CLEANUP_SECONDS,
    CLOSE_SECONDS,
    FILE_ID_KEY,
    GENERATION_KEY,
    OPERATION_SECONDS,
    SECRET_LABEL,
    ResolvedDatabase,
    VectorDatabaseOpener,
    check_workspace_provider,
    failure_reason,
    failure_tag,
    fixed_address,
    is_postgres_address,
    opened,
    operator_address,
    operator_database,
    operator_identity,
    public_addresses,
    region_of,
    same_database,
    speaks_postgres,
    tenant_database,
    without_secrets,
)
from gateway.services.vector_stores._idle import work_queued
from gateway.services.vector_stores._removals import (
    collections_of,
    keep_for_removals,
    late_writes_window,
    stage_file_removal,
    stage_store_removal,
    stage_unrecorded_collections,
)
from gateway.services.web_retrieval_network import RetrievalTargetError, validate_retrieval_target

_NO_PROBE: dict[str, Any] = {
    "last_probe_at": None,
    "last_probe_ok": None,
    "last_probe_error": None,
    "capabilities": None,
}

_OTHERS_FILES_NAMED = 5

ADDRESS_CHECK_SECONDS = 10.0

# One collection the new key can see settles it, so more are tried only for those deleted behind Otari's back.
_COLLECTIONS_CHECKED = 10
STARTUP_CHECK_SECONDS = 5.0

_KEY_UNREADABLE = "key_unreadable"
_DEPLOYMENT_KEY_MISSING = "secret_key_unavailable"


# Lock order for every transaction holding several: organization, identity, workspace, connection,
# store, run, file, job, forgotten record.


@contextmanager
def refusing_a_deleted_caller() -> Iterator[None]:
    try:
        yield
    except CallerGone:
        raise CallerKeyGoneError from None


class WorkspaceChecks(Protocol):
    async def resolve_visible_workspace(self, *, user: User, workspace_id: uuid.UUID) -> Workspace: ...

    async def require_workspace_management_access(self, *, user: User, workspace: Workspace) -> None: ...

    async def has_workspace_management_access(self, *, user: User, workspace: Workspace) -> bool: ...

    async def lock_and_recheck_management(
        self, *, user_id: uuid.UUID, workspace_id: uuid.UUID, organization_id: uuid.UUID
    ) -> None: ...

    async def lock_workspace(self, workspace_id: uuid.UUID) -> None: ...


@dataclass(frozen=True)
class _Manager:
    user_id: uuid.UUID
    workspace_id: uuid.UUID
    organization_id: uuid.UUID

    @classmethod
    def of(cls, user: User, workspace: Workspace) -> "_Manager":
        return cls(user_id=user.id, workspace_id=workspace.id, organization_id=workspace.organization_id)


class ReadableFiles(Protocol):
    async def stored_file(self, file_id: str, scope: FileScope) -> Any: ...


AddressCheck = Callable[[str], Awaitable[None]]


def could_be_an_id(value: str) -> bool:
    """PostgreSQL refuses a NUL in a text parameter, so a value failing this is answered as a
    missing ID before any query.
    """
    return could_name_a_file(value)


async def check_public_address(api_base: str) -> None:
    try:
        if is_postgres_address(api_base):
            address = PostgresAddress.parse(api_base)
            await public_addresses(address.host, address.port)
        else:
            await validate_retrieval_target(api_base)
    except RetrievalTargetError as exc:
        raise VectorDatabaseSettingRefusedError("api_base", f"must reach a public address: {exc}") from None


@dataclass(frozen=True)
class StoreCaller:
    workspace_id: uuid.UUID
    user_id: str | None
    may_read_files: bool
    api_key_id: str | None = None
    may_run_inference: bool = True
    client_country: str | None = None

    @property
    def file_scope(self) -> FileScope:
        return FileScope(user_id=self.user_id or "", workspace_id=self.workspace_id)

    @property
    def audience(self) -> StoreAudience:
        return StoreAudience(workspace_id=self.workspace_id, user_id=self.user_id)


@dataclass(frozen=True)
class PageRequest:
    DEFAULT_LIMIT: ClassVar[int] = 20
    MAX_LIMIT: ClassVar[int] = 100

    limit: int = DEFAULT_LIMIT
    order: Literal["asc", "desc"] = "desc"
    after: str | None = None
    before: str | None = None


async def reached_store(
    repos: VectorStoreRepositories, caller: StoreCaller, store_id: str, *, lock: bool = False, hold: bool = False
) -> VectorStore:
    if not could_be_an_id(store_id):
        raise VectorStoreNotFoundError
    stores = repos.stores
    read = stores.reachable_locked if lock else stores.reachable_held if hold else stores.reachable
    row = await read(store_id, caller.audience)
    if row is None:
        raise VectorStoreNotFoundError
    return row


def _now() -> datetime:
    return datetime.now(UTC)


def _counts(tally: FileTally) -> FileCounts:
    counts = FileCounts(**{status: tally.by_status.get(status, 0) for status in VectorStoreFileStatus})
    counts.total = sum(tally.by_status.values())
    return counts


def _expiry(expires_after: ExpiresAfter | None, last_active_at: datetime) -> datetime | None:
    return None if expires_after is None else last_active_at + timedelta(days=expires_after.days)


def _activity(store: VectorStore, now: datetime) -> dict[str, Any]:
    expires_after = None if store.expires_after is None else ExpiresAfter.model_validate(store.expires_after)
    return {"last_active_at": now, "expires_at": _expiry(expires_after, now)}


type _Probed = tuple[uuid.UUID, int, str, str, str | None, str | None]


def _probed(row: VectorDatabaseConnection) -> _Probed:
    return row.id, row.revision, row.provider, row.api_base, row.encrypted_api_key, row.ca_certificate


def _no_probe(row: VectorDatabaseConnection | None) -> dict[str, Any]:
    return {**_NO_PROBE, "revision": 0 if row is None else row.revision + 1}


# Keys shorter than this show no suffix, so the four characters shown stay under a fifth of the key.
_SHORTEST_KEY_SHOWN = 20


def _last4(provider: str, api_key: str | None) -> str | None:
    """None for a password: a person may have chosen it, so no part of it is shown."""
    if speaks_postgres(provider) or not api_key or len(api_key) < _SHORTEST_KEY_SHOWN:
        return None
    return api_key[-4:]


def _split_password(api_base: str) -> tuple[str, str | None]:
    """The address as it is stored and shown, and the password a PostgreSQL one held.

    Every address is stored to verify the server: ``require``, which providers put in the strings they show, asks
    for less than that, and ``disable`` for no encryption at all.
    """
    if not is_postgres_address(api_base):
        _check_url(api_base)
        return api_base, None
    try:
        address, password = PostgresAddress.split(api_base)
    except ValueError as exc:
        raise VectorDatabaseSettingRefusedError("api_base", f"is not accepted: {exc}") from None
    if address.sslmode == "disable":
        raise VectorDatabaseSettingRefusedError("api_base", "must not turn TLS off with sslmode")
    if address.sslrootcert is not None:
        raise VectorDatabaseSettingRefusedError(
            "api_base", "must not name a certificate file; send the certificate as ca_certificate"
        )
    stored = str(replace(address, sslmode="verify-full"))
    if len(stored) > MAX_API_BASE_CHARS:
        raise VectorDatabaseSettingRefusedError("api_base", "is too long")
    return stored, password


def _one_key(api_key: str | None, password: str | None) -> str | None:
    if api_key and password:
        raise VectorDatabaseSettingRefusedError("api_key", "must not be sent beside a password in api_base")
    return api_key or password


def _checked_certificate(ca_certificate: str | None) -> str | None:
    if ca_certificate is None:
        return None
    try:
        return check_ca_certificate(ca_certificate)
    except ValueError as exc:
        raise VectorDatabaseSettingRefusedError("ca_certificate", f"is not accepted: {exc}") from None


def _refuse_another_providers_address(provider: str, api_base: str) -> None:
    try:
        hosted = hosted_provider_at(api_base)
    except ValueError as exc:
        raise VectorDatabaseSettingRefusedError("api_base", f"is not accepted: {exc}") from None
    if hosted not in (None, provider):
        raise VectorDatabaseSettingRefusedError("api_base", f"is {hosted}'s own address: set provider to {hosted}")


def _check_fits(provider: str, api_base: str, *, has_key: bool, has_certificate: bool) -> None:
    if speaks_postgres(provider):
        if not is_postgres_address(api_base):
            raise VectorDatabaseSettingRefusedError(
                "api_base", f"must be a PostgreSQL address for {provider}: postgresql://user@host:5432/database"
            )
        if not has_key:
            raise VectorDatabaseSettingRefusedError("api_key", f"must hold the database user's password for {provider}")
        return
    if is_postgres_address(api_base):
        raise VectorDatabaseSettingRefusedError("api_base", f"must be a web address for {provider}")
    if has_certificate:
        raise VectorDatabaseSettingRefusedError("ca_certificate", f"is not supported for {provider}")
    _require_tls_for_key(api_base, has_key)


def _address_for(provider: str, api_base: str | None) -> tuple[str, str | None]:
    """The address as it is stored, and the password a PostgreSQL one held."""
    fixed = fixed_address(provider)
    if fixed is None:
        if api_base is None:
            raise VectorDatabaseSettingRefusedError("api_base", f"is required for {provider}")
        return _split_password(api_base)
    if api_base is not None and api_base.rstrip("/") != fixed:
        raise VectorDatabaseSettingRefusedError("api_base", f"cannot be set for {provider}, which has one address")
    return fixed, None


def _check_region(provider: str, region: str | None) -> None:
    if region is None:
        return
    try:
        AnyVector.get_provider_class(provider).check_region(region)
    except ValueError as exc:
        raise VectorDatabaseSettingRefusedError("region", f"was refused: {exc}") from None


def _require_key(provider: str, has_key: bool) -> None:
    if not has_key and AnyVector.get_provider_metadata(provider).requires_api_key:
        raise VectorDatabaseSettingRefusedError("api_key", f"is required for {provider}")


def _check_url(api_base: str) -> None:
    try:
        parts = urlsplit(api_base)
        parts.port  # noqa: B018 - reading it is the check: a malformed port raises here
    except ValueError:
        raise VectorDatabaseSettingRefusedError("api_base", "must be a valid URL") from None
    if not parts.scheme or not parts.hostname:
        raise VectorDatabaseSettingRefusedError("api_base", "must be a valid URL")
    if parts.query or parts.fragment or api_base.rstrip().endswith(("?", "#")):
        raise VectorDatabaseSettingRefusedError("api_base", "must not have a query string or fragment")


def _require_tls_for_key(api_base: str, has_key: bool) -> None:
    if has_key and urlsplit(api_base).scheme.lower() != "https":
        raise VectorDatabaseSettingRefusedError("api_base", "must use https when an api_key is set")


def _encrypted(api_key: str | None) -> str | None:
    if not api_key:
        return None
    try:
        return encrypt_secret(api_key)
    except SecretBoxUnavailableError:
        raise SecretBoxUnavailableTenancyError(SECRET_LABEL) from None


@dataclass(frozen=True)
class _KeyCheck:
    """What a new key could see of the collections made with the old one. ``missed`` is why it is not known to be for
    the same account, or None when it saw one; it holds for the connection as ``probed`` only.
    """

    probed: _Probed | None
    missed: str | None


@dataclass(frozen=True)
class _Settled:
    """A connection as a change to it leaves it. ``api_key`` is the new one, when ``key_sent``."""

    provider: str
    api_base: str
    api_key: str | None = field(repr=False)
    key_sent: bool
    certificate: str | None = field(repr=False)
    region: str | None


class VectorStoreService:
    def __init__(
        self,
        uow: UnitOfWork,
        repositories: VectorStoreRepositories,
        *,
        workspaces: WorkspaceChecks,
        files: ReadableFiles | None,
        config: GatewayConfig,
        databases: VectorDatabaseOpener,
        check_address: AddressCheck = check_public_address,
    ) -> None:
        self._uow = uow
        self._repos = repositories
        self._workspaces = workspaces
        self._files = files
        self._config = config
        self._databases = databases
        self._check_address = check_address

    def _check_provider(self, provider: str) -> None:
        supported = AnyVector.get_supported_providers()
        if provider not in supported:
            raise VectorDatabaseSettingRefusedError("provider", f"must be one of {', '.join(supported)}")
        check_workspace_provider(self._config, provider)

    def _settled(self, row: VectorDatabaseConnection, request: VectorDatabaseConnectionUpdate) -> _Settled:
        """What ``row`` becomes with the request applied, refused here when it is not a connection Otari takes. Dials
        nothing, so a key is only ever tried at the address it ends up stored with.
        """
        sent = request.model_fields_set
        for name in ("provider", "api_base"):
            if name in sent and getattr(request, name) is None:
                raise VectorDatabaseSettingRefusedError(name, "cannot be cleared")
        provider = request.provider or row.provider
        self._check_provider(provider)
        api_base, password = row.api_base, None
        if provider != row.provider or request.api_base is not None:
            hosted = fixed_address(provider) is not None or fixed_address(row.provider) is not None
            kept_base = None if hosted and provider != row.provider else row.api_base
            api_base, password = _address_for(provider, request.api_base or kept_base)
        api_key = _one_key(request.api_key, password)
        key_sent = "api_key" in sent or password is not None
        has_key = api_key is not None if key_sent else row.encrypted_api_key is not None
        region = request.region if "region" in sent else row.region if provider == row.provider else None
        if "region" in sent:
            _check_region(provider, region)
        certificate = _checked_certificate(request.ca_certificate)
        if "ca_certificate" not in sent and speaks_postgres(provider):
            certificate = row.ca_certificate
        moves = (provider, api_base) != (row.provider, row.api_base)
        if moves or api_key is not None:
            _refuse_another_providers_address(provider, api_base)
        _check_fits(provider, api_base, has_key=has_key, has_certificate=certificate is not None)
        if moves and row.encrypted_api_key is not None and not key_sent:
            raise VectorDatabaseSettingRefusedError(
                "api_key", "must be sent again with a new api_base, since the next call sends it there"
            )
        if key_sent or moves:
            _require_key(provider, has_key)
        return _Settled(provider, api_base, api_key, key_sent, certificate, region)

    async def get_connection(self, *, user: User, workspace_id: uuid.UUID) -> VectorDatabaseConnectionPublic:
        workspace = await self._workspaces.resolve_visible_workspace(user=user, workspace_id=workspace_id)
        async with self._uow:
            row = await self._repos.connections.for_workspace(workspace.id)
            if row is None:
                raise VectorDatabaseConnectionNotFoundError
            return VectorDatabaseConnectionPublic.of(row)

    async def put_connection(
        self, *, user: User, workspace_id: uuid.UUID, request: VectorDatabaseConnectionWrite
    ) -> VectorDatabaseConnectionPublic:
        manager = _Manager.of(user, await self._managed_workspace(user, workspace_id))
        self._check_provider(request.provider)
        api_base, password = _address_for(request.provider, request.api_base)
        _refuse_another_providers_address(request.provider, api_base)
        _check_region(request.provider, request.region)
        api_key = _one_key(request.api_key, password)
        certificate = _checked_certificate(request.ca_certificate)
        _check_fits(request.provider, api_base, has_key=api_key is not None, has_certificate=certificate is not None)
        _require_key(request.provider, api_key is not None)
        await self._checked_address(api_base)
        key_check = await self._check_new_key(manager.workspace_id, request.provider, api_base, api_key)
        values: dict[str, Any] = {
            "provider": request.provider,
            "api_base": api_base,
            "region": request.region,
            "encrypted_api_key": _encrypted(api_key),
            "last4": _last4(request.provider, api_key),
            "ca_certificate": certificate,
            "default_embedding_model": request.default_embedding_model,
            "default_embedding_dimension": request.default_embedding_dimension,
            **_NO_PROBE,
        }
        kept = False
        async with self._uow:
            await self._still_managing(manager)
            row = await self._repos.connections.for_workspace_locked(manager.workspace_id)
            if row is None:
                try:
                    row = await self._repos.connections.add(workspace_id=manager.workspace_id, **values)
                except ConnectionAlreadyStored:
                    raise ConnectionChangeRefusedError from None
                except WorkspaceGone:
                    raise WorkspaceNotFoundError(manager.workspace_id) from None
            else:
                if (row.provider, row.api_base) != (request.provider, api_base):
                    kept = await self._refuse_move_in_use(row, manager.organization_id)
                elif fixed_address(row.provider) is not None:
                    kept = await self._refuse_other_account_in_use(row, key_check, manager.organization_id)
                row = await self._repos.connections.change(row, {**values, **_no_probe(row)})
            return VectorDatabaseConnectionPublic.of(row, former_key_in_use=kept)

    async def update_connection(
        self, *, user: User, workspace_id: uuid.UUID, request: VectorDatabaseConnectionUpdate
    ) -> VectorDatabaseConnectionPublic:
        manager = _Manager.of(user, await self._managed_workspace(user, workspace_id))
        sent = request.model_fields_set
        async with self._uow:
            row = await self._repos.connections.for_workspace(manager.workspace_id)
            if row is None:
                raise VectorDatabaseConnectionNotFoundError
            before = row.provider, row.api_base
            change = self._settled(row, request)
        # Nothing is dialed before here: the request is one the connection can become.
        if "api_base" in sent:
            await self._checked_address(change.api_base)
        key_check = await self._check_new_key(
            manager.workspace_id, change.provider, change.api_base, change.api_key if change.key_sent else None
        )
        async with self._uow:
            await self._still_managing(manager)
            row = await self._repos.connections.for_workspace_locked(manager.workspace_id)
            if row is None:
                raise VectorDatabaseConnectionNotFoundError
            # A key is for the database the connection was on when it was sent, never for one it moved to since.
            if change.key_sent and (row.provider, row.api_base) != before:
                raise ConnectionMovedMeanwhileError
            change = self._settled(row, request)
            provider, api_base = change.provider, change.api_base
            kept = False
            values: dict[str, Any] = {}
            if change.region != row.region:
                values["region"] = change.region
            if (provider, api_base) != (row.provider, row.api_base):
                kept = await self._refuse_move_in_use(row, manager.organization_id)
                values.update(provider=provider, api_base=api_base, **_no_probe(row))
            elif change.key_sent and fixed_address(provider) is not None:
                kept = await self._refuse_other_account_in_use(row, key_check, manager.organization_id)
            if change.key_sent:
                values.update(
                    encrypted_api_key=_encrypted(change.api_key),
                    last4=_last4(provider, change.api_key),
                    **_no_probe(row),
                )
            if change.certificate != row.ca_certificate:
                values.update(ca_certificate=change.certificate, **_no_probe(row))
            for name in ("default_embedding_model", "default_embedding_dimension"):
                if name in sent:
                    values[name] = getattr(request, name)
            if (
                "default_embedding_model" in sent
                and request.default_embedding_model != row.default_embedding_model
                and "default_embedding_dimension" not in sent
            ):
                values["default_embedding_dimension"] = None
            if values:
                row = await self._repos.connections.change(row, values)
            return VectorDatabaseConnectionPublic.of(row, former_key_in_use=kept)

    async def delete_connection(self, *, user: User, workspace_id: uuid.UUID) -> None:
        manager = _Manager.of(user, await self._managed_workspace(user, workspace_id))
        async with self._uow:
            await self._still_managing(manager)
            row = await self._repos.connections.for_workspace_locked(manager.workspace_id)
            if row is None:
                raise VectorDatabaseConnectionNotFoundError
            in_use = await self._repos.stores.count_on_connection(row.id)
            if in_use:
                raise ConnectionInUseError(in_use)
            await keep_for_removals(self._repos, row, manager.organization_id)
            await self._repos.connections.remove(row)

    async def test_connection(self, *, user: User, workspace_id: uuid.UUID) -> VectorDatabaseConnectionPublic:
        workspace = await self._managed_workspace(user, workspace_id)
        manager = _Manager.of(user, workspace)
        async with self._uow:
            row = await self._repos.connections.for_workspace(workspace.id)
            if row is None:
                raise VectorDatabaseConnectionNotFoundError
            probed = _probed(row)
            database: ResolvedDatabase | None
            unreadable: str | None = None
            try:
                database = self._tenant_database(row, use_recorded_capabilities=False)
            except WorkspacePostgresDisabledError:
                raise
            except VectorDatabaseUnavailableError:
                database, unreadable = None, _KEY_UNREADABLE
            except SecretBoxUnavailableTenancyError:
                database, unreadable = None, _DEPLOYMENT_KEY_MISSING
        ok, error, capabilities = True, None, None
        if database is None:
            ok, error = False, unreadable
        else:
            try:
                async with self._opened(database, deadline=OPERATION_SECONDS) as client:
                    found = await client.probe()
                capabilities = sorted(capability.value for capability in found)
            except (AnyVectorError, ValueError, TimeoutError) as exc:
                ok, error = False, failure_tag(exc)
        if not ok:
            logger.info("Vector database connection test failed for workspace %s: %s", manager.workspace_id, error)
        async with self._uow:
            await self._still_managing(manager)
            row = await self._repos.connections.for_workspace_locked(manager.workspace_id)
            if row is None:
                raise VectorDatabaseConnectionNotFoundError
            if _probed(row) == probed:
                row = await self._repos.connections.record_probe(
                    row, at=_now(), ok=ok, error=error, capabilities=capabilities
                )
            return VectorDatabaseConnectionPublic.of(row)

    async def create_store(self, caller: StoreCaller, request: VectorStoreCreateRequest) -> VectorStoreObject:
        """Any failure once the collection may exist drops it again, unless the store's row
        committed after all.
        """
        async with self._uow:
            connection = await self._repos.connections.for_workspace(caller.workspace_id)
            database = self._database_for(connection)
            if connection is None:
                await self._adopt_name(database)
            default_model, default_dimension = self._defaults(connection)
        if request.visibility == VectorStoreVisibility.PRIVATE.value and caller.user_id is None:
            raise PrivateStoreOwnerRequiredError
        model = request.embedding_model or default_model
        if model is None:
            raise EmbeddingModelRequiredError
        dimension = request.embedding_dimension
        if dimension is None and model == default_model:
            dimension = default_dimension
        if request.file_ids:
            self._require_file_reading(caller)
            self._require_inference(caller)
        for file_id in request.file_ids or ():
            await self._readable_files().stored_file(file_id, caller.file_scope)

        store_id = new_vector_store_id()
        collection = collection_name_for(store_id, 1)
        if dimension is not None:
            await self._ensure_collection(database, collection, dimension, caller.workspace_id)
        now = _now()
        try:
            with refusing_a_deleted_caller():
                return await self._record_store(caller, request, database, store_id, collection, model, dimension, now)
        except BaseException:
            if dimension is not None:
                await self._discard(database, collection, caller.workspace_id, store_id=store_id)
            raise

    async def _record_store(
        self,
        caller: StoreCaller,
        request: VectorStoreCreateRequest,
        database: ResolvedDatabase,
        store_id: str,
        collection: str,
        model: str,
        dimension: int | None,
        now: datetime,
    ) -> VectorStoreObject:
        async with self._uow:
            if database.connection_id is not None:
                await self._workspaces.lock_workspace(caller.workspace_id)
                current = await self._repos.connections.for_workspace_locked(caller.workspace_id)
                if (
                    current is None
                    or current.id != database.connection_id
                    or not same_database(self._tenant_database(current, use_recorded_capabilities=False), database)
                ):
                    raise ConnectionChangedError
            row = await self._repos.stores.add(
                id=store_id,
                workspace_id=caller.workspace_id,
                connection_id=database.connection_id,
                operator_database=database.operator_identity,
                created_by=caller.user_id,
                visibility=request.visibility,
                name=request.name,
                metadata_=dict(request.metadata or {}),
                expires_after=None if request.expires_after is None else request.expires_after.model_dump(),
                expires_at=_expiry(request.expires_after, now),
                last_active_at=now,
                collection_name=collection,
                collection_created=dimension is not None,
                collection_region=None if dimension is None else region_of(database),
                embedding_model=model,
                embedding_dimension=dimension,
                embedding_dimension_requested=request.embedding_dimension is not None,
            )
            chunking = resolved_chunking(request.chunking_strategy)
            for file_id in dict.fromkeys(request.file_ids or ()):
                await self._attach(row.id, file_id, chunking=chunking, attributes=None, caller=caller)
            return await self._public_store(row)

    async def list_stores(self, caller: StoreCaller, page: PageRequest) -> VectorStoreList:
        async with self._uow:
            cut = PageCut(
                limit=page.limit,
                ascending=page.order == "asc",
                after=await self._store_cursor(page.after, caller.audience),
                before=await self._store_cursor(page.before, caller.audience),
            )
            rows = list(await self._repos.stores.page(caller.audience, cut))
            has_more = len(rows) > page.limit
            rows = rows[: page.limit]
            if not cut.reads_forward:
                rows.reverse()
            tallies = await self._repos.files.tallies([row.id for row in rows])
            reindexes = await self._repos.reindexes.latest_of([row.id for row in rows])
            now = _now()
            data = [
                VectorStoreObject.of(
                    row,
                    counts=_counts(tallies[row.id]),
                    usage_bytes=tallies[row.id].usage_bytes,
                    now=now,
                    last_reindex=reindexes.get(row.id),
                )
                for row in rows
            ]
        return VectorStoreList(
            data=data,
            first_id=data[0].id if data else None,
            last_id=data[-1].id if data else None,
            has_more=has_more,
        )

    async def reachable_store_ids(self, caller: StoreCaller, store_ids: Collection[str]) -> dict[str, bool]:
        """Which of ``store_ids`` name a store the caller reaches, each with whether a delete of it has started.

        A private store of another member is not reached.
        """
        async with self._uow:
            return await self._repos.stores.reachable_among(store_ids, caller.audience)

    async def get_store(self, caller: StoreCaller, store_id: str) -> VectorStoreObject:
        async with self._uow:
            return await self._public_store(await self._store(caller, store_id))

    async def update_store(
        self, caller: StoreCaller, store_id: str, request: VectorStoreUpdateRequest
    ) -> VectorStoreObject:
        sent = request.model_fields_set
        if "embedding_model" in sent or "embedding_dimension" in sent:
            raise EmbeddingModelChangeRefusedError
        async with self._uow:
            row = await self._store(caller, store_id, lock=True)
            now = _now()
            values: dict[str, Any] = _activity(row, now)
            if "name" in sent:
                values["name"] = request.name
            if "metadata" in sent:
                values["metadata_"] = dict(request.metadata or {})
            if "expires_after" in sent:
                expires_after = request.expires_after
                values["expires_after"] = None if expires_after is None else expires_after.model_dump()
                values["expires_at"] = _expiry(expires_after, now)
            if request.visibility is not None and request.visibility != row.visibility:
                if row.created_by is None or row.created_by != caller.user_id:
                    raise VisibilityChangeRefusedError
                if row.removing_at is not None:
                    raise VectorStoreBeingRemovedError
                if request.visibility == VectorStoreVisibility.PRIVATE.value:
                    await self._refuse_others_files(row.id, row.created_by)
                values["visibility"] = request.visibility
            row = await self._repos.stores.change(row, values)
            return await self._public_store(row)

    async def delete_store(self, caller: StoreCaller, store_id: str) -> VectorStoreDeleted:
        """Answers without reaching the database: a worker deletes the store's collections afterwards."""
        async with self._uow:
            held = await self._store(caller, store_id, lock=True)
            await self._stage_store_removal(held)
        return VectorStoreDeleted(id=store_id)

    async def list_managed_stores(
        self, *, user: User, workspace_id: uuid.UUID, page: PageRequest
    ) -> ManagedVectorStoreList:
        manager = _Manager.of(user, await self._managed_workspace(user, workspace_id))
        audience = StoreAudience.managing(manager.workspace_id)
        async with self._uow:
            cut = PageCut(
                limit=page.limit,
                ascending=page.order == "asc",
                after=await self._store_cursor(page.after, audience),
                before=await self._store_cursor(page.before, audience),
            )
            rows = list(await self._repos.stores.page(audience, cut))
            has_more = len(rows) > page.limit
            rows = rows[: page.limit]
            if not cut.reads_forward:
                rows.reverse()
            tallies = await self._repos.files.tallies([row.id for row in rows])
            data = [
                ManagedVectorStore.of(
                    row,
                    file_count=sum(tallies[row.id].by_status.values()),
                    usage_bytes=tallies[row.id].usage_bytes,
                )
                for row in rows
            ]
        return ManagedVectorStoreList(
            data=data,
            first_id=data[0].id if data else None,
            last_id=data[-1].id if data else None,
            has_more=has_more,
        )

    async def delete_managed_store(self, *, user: User, workspace_id: uuid.UUID, store_id: str) -> VectorStoreDeleted:
        manager = _Manager.of(user, await self._managed_workspace(user, workspace_id))
        if not could_be_an_id(store_id):
            raise VectorStoreNotFoundError
        async with self._uow:
            await self._still_managing(manager)
            held = await self._repos.stores.managed_locked(store_id, manager.workspace_id)
            if held is None:
                raise VectorStoreNotFoundError
            await self._stage_store_removal(held)
        logger.info(
            "Vector store %s deleted in workspace %s by manager %s", store_id, manager.workspace_id, manager.user_id
        )
        return VectorStoreDeleted(id=store_id)

    async def _stage_store_removal(self, held: VectorStore) -> None:
        now = _now()
        await stage_store_removal(self._repos, held, now=now, late_until=now + late_writes_window(self._config))

    async def forget_store(self, *, user: User, workspace_id: uuid.UUID, store_id: str) -> ForgottenVectorStorePublic:
        manager = _Manager.of(user, await self._managed_workspace(user, workspace_id))
        if not could_be_an_id(store_id):
            raise VectorStoreNotFoundError
        async with self._uow:
            await self._still_managing(manager)
            store = await self._repos.stores.managed_locked(store_id, manager.workspace_id)
            if store is None:
                raise VectorStoreNotFoundError
            may_exist = store.collection_created or store.embedding_target is not None
            collections = await collections_of(self._repos, store)
            if not may_exist:
                collections.remove(store.collection_name)
            where: dict[str, Any]
            if store.connection_id is None:
                if self._on_configured_operator_database(store.operator_database):
                    raise SharedDatabaseForgetRefusedError
                provider = (store.operator_database or "").partition(":")[0]
                where = {"connection_id": None, "provider": provider, "api_base": None}
                logger.warning(
                    "Vector store %s on a former deployment database forgotten; its collections may remain: %s",
                    store.id,
                    ", ".join(collections),
                )
            else:
                connection = await self._repos.connections.in_workspace(store.connection_id, manager.workspace_id)
                if connection is None:  # pragma: no cover - RESTRICT keeps a store's connection while it exists
                    raise NoVectorDatabaseError
                where = {
                    "connection_id": connection.id,
                    "provider": connection.provider,
                    "api_base": without_secrets(connection.api_base),
                }
            record = await self._repos.forgotten.add(
                workspace_id=manager.workspace_id,
                vector_store_id=store.id,
                # Managers read every record: a private store's name stays the creator's to know.
                vector_store_name=store.name if store.visibility == VectorStoreVisibility.WORKSPACE.value else None,
                collection_names=collections,
                forgotten_by=str(manager.user_id),
                created_by=store.created_by,
                visibility=store.visibility,
                **where,
            )
            await self._repos.stores.remove(store)
            logger.info(
                "Vector store %s forgotten in workspace %s by user %s", store_id, manager.workspace_id, manager.user_id
            )
            return ForgottenVectorStorePublic.of(record, names_creator=True)

    async def list_forgotten(
        self, *, user: User, workspace_id: uuid.UUID, page: PageRequest
    ) -> ForgottenVectorStoreList:
        workspace = await self._workspaces.resolve_visible_workspace(user=user, workspace_id=workspace_id)
        manages = await self._workspaces.has_workspace_management_access(user=user, workspace=workspace)
        return await self._forgotten_page(workspace.id, page, member=None if manages else str(user.id))

    async def list_all_forgotten(
        self, page: PageRequest, *, workspace_id: uuid.UUID | None
    ) -> ForgottenVectorStoreList:
        return await self._forgotten_page(workspace_id, page)

    async def _forgotten_page(
        self, workspace_id: uuid.UUID | None, page: PageRequest, *, member: str | None = None
    ) -> ForgottenVectorStoreList:
        async with self._uow:
            cut = PageCut(
                limit=page.limit,
                ascending=page.order == "asc",
                after=await self._forgotten_cursor(page.after, workspace_id, member),
                before=await self._forgotten_cursor(page.before, workspace_id, member),
            )
            rows = list(await self._repos.forgotten.page(workspace_id, cut, member=member))
        has_more = len(rows) > page.limit
        rows = rows[: page.limit]
        if not cut.reads_forward:
            rows.reverse()
        data = [ForgottenVectorStorePublic.of(row, names_creator=member is None) for row in rows]
        return ForgottenVectorStoreList(
            data=data,
            first_id=str(data[0].id) if data else None,
            last_id=str(data[-1].id) if data else None,
            has_more=has_more,
        )

    async def _forgotten_cursor(
        self, record_id: str | None, workspace_id: uuid.UUID | None, member: str | None
    ) -> tuple[datetime, uuid.UUID] | None:
        if record_id is None:
            return None
        try:
            parsed = uuid.UUID(record_id)
        except ValueError:
            raise ForgottenVectorStoreNotFoundError from None
        cursor = await self._repos.forgotten.cursor_of(parsed, workspace_id, member=member)
        if cursor is None:
            raise ForgottenVectorStoreNotFoundError
        return cursor

    async def attach_file(
        self, caller: StoreCaller, store_id: str, request: VectorStoreFileCreateRequest
    ) -> VectorStoreFileObject:
        self._require_file_reading(caller)
        self._require_inference(caller)
        async with self._uow:
            await self._store(caller, store_id)
        await self._readable_files().stored_file(request.file_id, caller.file_scope)
        with refusing_a_deleted_caller():
            async with self._uow:
                store = await self._store(caller, store_id, lock=True)
                if store.removing_at is not None:
                    raise VectorStoreBeingRemovedError
                row = await self._attach(
                    store.id,
                    request.file_id,
                    chunking=resolved_chunking(request.chunking_strategy),
                    attributes=request.attributes,
                    caller=caller,
                    resume=request.chunking_strategy is None and request.attributes is None,
                )
                await self._repos.stores.change(store, _activity(store, _now()))
                return VectorStoreFileObject.of(row)

    async def list_files(
        self, caller: StoreCaller, store_id: str, page: PageRequest, *, status: str | None
    ) -> VectorStoreFileList:
        async with self._uow:
            store = await self._store(caller, store_id)
            cut = PageCut(
                limit=page.limit,
                ascending=page.order == "asc",
                after=await self._file_cursor(store.id, page.after),
                before=await self._file_cursor(store.id, page.before),
            )
            rows = list(await self._repos.files.page(store.id, cut, status=status))
            has_more = len(rows) > page.limit
            rows = rows[: page.limit]
            if not cut.reads_forward:
                rows.reverse()
            data = [VectorStoreFileObject.of(row) for row in rows]
        return VectorStoreFileList(
            data=data,
            first_id=data[0].id if data else None,
            last_id=data[-1].id if data else None,
            has_more=has_more,
        )

    async def get_file(self, caller: StoreCaller, store_id: str, file_id: str) -> VectorStoreFileObject:
        async with self._uow:
            store = await self._store(caller, store_id)
            row = await self._attached(store.id, file_id)
            return VectorStoreFileObject.of(row)

    async def update_file(
        self, caller: StoreCaller, store_id: str, file_id: str, request: VectorStoreFileUpdateRequest
    ) -> VectorStoreFileObject:
        async with self._uow:
            store = await self._store(caller, store_id, hold=True)
            row = await self._attached(store.id, file_id, lock=True)
            row = await self._repos.files.change(row, {"attributes": request.attributes})
            return VectorStoreFileObject.of(row)

    async def remove_file(self, caller: StoreCaller, store_id: str, file_id: str) -> VectorStoreFileDeleted:
        """Answers without reaching the database: a worker deletes the file's chunks afterwards."""
        async with self._uow:
            store = await self._store(caller, store_id, hold=True)
            held = await self._attached(store.id, file_id, lock=True)
            now = _now()
            await stage_file_removal(
                self._repos, store, held, now=now, late_until=now + late_writes_window(self._config)
            )
        return VectorStoreFileDeleted(id=file_id)

    @staticmethod
    def _require_file_reading(caller: StoreCaller) -> None:
        if not caller.may_read_files:
            raise FileReadingRequiredError

    @staticmethod
    def _require_inference(caller: StoreCaller) -> None:
        if not caller.may_run_inference:
            raise InferenceRequiredError

    def _readable_files(self) -> ReadableFiles:
        if self._files is None:
            raise VectorStoresDisabledError
        return self._files

    async def _managed_workspace(self, user: User, workspace_id: uuid.UUID) -> Workspace:
        workspace = await self._workspaces.resolve_visible_workspace(user=user, workspace_id=workspace_id)
        await self._workspaces.require_workspace_management_access(user=user, workspace=workspace)
        return workspace

    def _opened(
        self, database: ResolvedDatabase, *, deadline: float | None = None, ends: float | None = None
    ) -> AbstractAsyncContextManager[AnyVector]:
        return opened(self._databases, database, deadline=deadline, ends=ends, close_within=CLOSE_SECONDS)

    async def _still_managing(self, manager: _Manager) -> None:
        await self._workspaces.lock_and_recheck_management(
            user_id=manager.user_id, workspace_id=manager.workspace_id, organization_id=manager.organization_id
        )

    async def _checked_address(self, api_base: str) -> None:
        if not await self._uow.release():
            raise ConnectionNotSavedError
        try:
            async with asyncio.timeout(ADDRESS_CHECK_SECONDS):
                await self._check_address(api_base)
        except TimeoutError:
            raise VectorDatabaseSettingRefusedError("api_base", "could not be resolved in time") from None

    async def _refuse_move_in_use(self, row: VectorDatabaseConnection, organization_id: uuid.UUID) -> bool:
        """A removal still waiting on the connection keeps the database it leaves, where its chunks are."""
        if await self._repos.stores.count_on_connection(row.id):
            raise ConnectionChangeRefusedError
        return await keep_for_removals(self._repos, row, organization_id)

    async def _check_new_key(
        self, workspace_id: uuid.UUID, provider: str, api_base: str, api_key: str | None
    ) -> _KeyCheck:
        """Asks the database, outside any transaction, whether ``api_key`` sees a collection made with the key stored.

        At a hosted provider every account has the same address, so a key for another account would otherwise leave
        the stores empty, and have removals find nothing to delete and end as done. ``provider`` and ``api_base`` are
        what the connection is about to hold, and the key goes nowhere else.
        """
        if api_key is None or api_base != fixed_address(provider):
            return _KeyCheck(None, None)
        async with self._uow:
            row = await self._repos.connections.for_workspace(workspace_id)
            if row is None or (row.provider, row.api_base) != (provider, api_base):
                return _KeyCheck(None, None)
            probed = _probed(row)
            try:
                if self._tenant_database(row, use_recorded_capabilities=False).api_key == api_key:
                    return _KeyCheck(probed, None)
            except (VectorDatabaseUnavailableError, SecretBoxUnavailableTenancyError):
                pass
            database = ResolvedDatabase(
                provider=provider,
                api_base=api_base,
                api_key=api_key,
                tenant_chosen=True,
                connection_id=row.id,
            )
            names = [
                *await self._repos.stores.collections_on_connection(row.id),
                *await self._repos.reindexes.collections_on_connection(row.id),
                *await self._repos.leftovers.collections_waiting_on(row.id),
            ]
        missed = "none of them was found with it"
        try:
            async with self._opened(database, deadline=CLEANUP_SECONDS) as client:
                for some in batched(names, _COLLECTIONS_CHECKED):
                    seen = await asyncio.gather(*map(client.describe_collection, some), return_exceptions=True)
                    if any(not isinstance(each, BaseException) for each in seen):
                        return _KeyCheck(probed, None)
                    for each in seen:
                        if isinstance(each, BaseException) and not isinstance(each, NotFoundError):
                            raise each
        except (AnyVectorError, ValueError, TimeoutError) as exc:
            missed = failure_reason(exc)
        return _KeyCheck(probed, missed)

    async def _refuse_other_account_in_use(
        self, row: VectorDatabaseConnection, check: _KeyCheck, organization_id: uuid.UUID
    ) -> bool:
        """A key not known to be for the same account is a move: refused while a store has a collection, and leaving
        the old key with the removals that still need it. Whether any did."""
        if check.probed == _probed(row) and check.missed is None:
            return False
        stores = await self._repos.stores.collections_on_connection(row.id)
        if stores or await self._repos.reindexes.collections_on_connection(row.id):
            otherwise = (
                "delete or forget the stores first"
                if stores
                else "first cancel the re-indexes of the stores that are still empty: they may have made an index there"
            )
            raise VectorDatabaseSettingRefusedError(
                "api_key",
                f"must be for the {row.provider} account that holds this workspace's vector stores, which could not "
                f"be confirmed ({check.missed or 'the connection changed meanwhile'}). Use a key for that account, "
                f"or {otherwise}",
            )
        now = _now()
        late_until = now + late_writes_window(self._config)
        await stage_unrecorded_collections(self._repos, row, now=now, late_until=late_until)
        return await keep_for_removals(self._repos, row, organization_id)

    async def _store(
        self, caller: StoreCaller, store_id: str, *, lock: bool = False, hold: bool = False
    ) -> VectorStore:
        return await reached_store(self._repos, caller, store_id, lock=lock, hold=hold)

    async def _refuse_others_files(self, store_id: str, creator: str) -> None:
        named, total = await self._repos.files.attached_by_others(store_id, creator, limit=_OTHERS_FILES_NAMED)
        if total:
            raise OthersFilesBlockPrivateError(named, total)

    async def _attached(self, store_id: str, file_id: str, *, lock: bool = False) -> VectorStoreFile:
        if not could_be_an_id(file_id):
            raise VectorStoreFileNotFoundError
        files = self._repos.files
        row = await (files.in_store_locked(store_id, file_id) if lock else files.in_store(store_id, file_id))
        if row is None:
            raise VectorStoreFileNotFoundError
        return row

    async def _store_cursor(self, store_id: str | None, audience: StoreAudience) -> tuple[datetime, str] | None:
        if store_id is None:
            return None
        if not could_be_an_id(store_id):
            raise VectorStoreNotFoundError
        cursor = await self._repos.stores.cursor_of(store_id, audience)
        if cursor is None:
            raise VectorStoreNotFoundError
        return cursor

    async def _file_cursor(self, store_id: str, file_id: str | None) -> tuple[datetime, str] | None:
        if file_id is None:
            return None
        if not could_be_an_id(file_id):
            raise VectorStoreFileNotFoundError
        cursor = await self._repos.files.cursor_of(store_id, file_id)
        if cursor is None:
            raise VectorStoreFileNotFoundError
        return cursor

    async def _public_store(self, row: VectorStore) -> VectorStoreObject:
        tally = (await self._repos.files.tallies([row.id]))[row.id]
        return VectorStoreObject.of(
            row,
            counts=_counts(tally),
            usage_bytes=tally.usage_bytes,
            now=_now(),
            last_reindex=(await self._repos.reindexes.latest_of([row.id])).get(row.id),
        )

    async def _attach(
        self,
        store_id: str,
        file_id: str,
        *,
        chunking: dict[str, Any],
        attributes: dict[str, Any] | None,
        caller: StoreCaller,
        resume: bool = False,
    ) -> VectorStoreFile:
        """The caller holds the store's lock; the attachment and then its job are locked after it,
        in that order.
        """
        existing = await self._repos.files.in_store(store_id, file_id)
        if existing is not None and existing.removing_at is not None:
            raise VectorStoreBeingRemovedError
        if existing is not None:
            if resume and existing.status == VectorStoreFileStatus.FAILED:
                return await self._resume(store_id, file_id, caller)
            raise VectorStoreFileAlreadyAttachedError
        try:
            row = await self._repos.files.add(
                vector_store_id=store_id,
                file_id=file_id,
                attached_by=caller.user_id,
                status=VectorStoreFileStatus.IN_PROGRESS,
                chunking_strategy=chunking,
                attributes=attributes,
            )
        except FileAlreadyAttached:
            raise VectorStoreFileAlreadyAttachedError from None
        except StoreGone:
            raise VectorStoreNotFoundError from None
        self._repos.jobs.after_commit(work_queued.raise_)
        await self._repos.jobs.enqueue(
            vector_store_id=store_id,
            workspace_id=caller.workspace_id,
            file_id=file_id,
            kind=VectorStoreJobKind.INGEST_FILE,
            api_key_id=caller.api_key_id,
            user_id=caller.user_id,
            client_country=caller.client_country,
        )
        return row

    async def _resume(self, store_id: str, file_id: str, caller: StoreCaller) -> VectorStoreFile:
        existing = await self._repos.files.in_store_locked(store_id, file_id)
        latest = await self._repos.jobs.latest_for_file(store_id, file_id)
        job = None if latest is None or existing is None else await self._repos.jobs.locked(latest.id)
        if (
            existing is None
            or existing.status != VectorStoreFileStatus.FAILED
            or job is None
            or job.status != VectorStoreJobStatus.FAILED
            or not (job.checkpoint or {}).get("resumable")
        ):
            raise VectorStoreFileAlreadyAttachedError
        now = _now()
        self._repos.jobs.after_commit(work_queued.raise_)
        requeued = await self._repos.jobs.requeue_kept(
            job.id,
            attempts=job.attempts,
            kept_until=job.kept_until,
            values={
                "status": VectorStoreJobStatus.QUEUED,
                "uncounted_attempts": job.attempts,
                "kept_until": None,
                "run_after": now,
                "claimed_by": None,
                "heartbeat_at": None,
                "last_error": None,
                "api_key_id": caller.api_key_id,
                "user_id": caller.user_id,
                "client_country": caller.client_country,
                "updated_at": now,
            },
        )
        if not requeued:
            raise VectorStoreFileAlreadyAttachedError
        return await self._repos.files.change(
            existing,
            {"status": VectorStoreFileStatus.IN_PROGRESS, "last_error_code": None, "last_error_message": None},
        )

    def _defaults(self, connection: VectorDatabaseConnection | None) -> tuple[str | None, int | None]:
        if connection is not None and connection.default_embedding_model is not None:
            return connection.default_embedding_model, connection.default_embedding_dimension
        return self._config.vector_store_default_embedding_model, self._config.vector_store_default_embedding_dimension

    def _database_for(self, connection: VectorDatabaseConnection | None) -> ResolvedDatabase:
        if connection is not None:
            return self._tenant_database(connection, use_recorded_capabilities=True)
        return self._operator_database()

    def _operator_database(self) -> ResolvedDatabase:
        return operator_database(self._config)

    async def _adopt_name(self, database: ResolvedDatabase) -> None:
        address, name = database.operator_address_identity, database.operator_identity
        if address is None or name is None or address == name:
            return
        await self._repos.stores.rename_operator_database(address, name)

    def _on_configured_operator_database(self, recorded: str | None) -> bool:
        try:
            database = self._operator_database()
        except NoVectorDatabaseError:
            return False
        return recorded is not None and recorded in (database.operator_identity, database.operator_address_identity)

    def _tenant_database(
        self, connection: VectorDatabaseConnection, *, use_recorded_capabilities: bool
    ) -> ResolvedDatabase:
        return tenant_database(self._config, connection, use_recorded_capabilities=use_recorded_capabilities)

    async def _ensure_collection(
        self, database: ResolvedDatabase, collection: str, dimension: int, workspace_id: uuid.UUID
    ) -> None:
        try:
            async with self._opened(database, deadline=OPERATION_SECONDS) as client:
                await client.create_collection(
                    collection, dimension=dimension, indexed_keys=[FILE_ID_KEY, GENERATION_KEY]
                )
        except (DimensionMismatchError, DistanceMismatchError) as exc:
            logger.warning("Could not create a vector store collection: %s", failure_tag(exc))
            raise VectorDatabaseUnavailableError(failure_reason(exc)) from None
        except (AnyVectorError, ValueError, TimeoutError) as exc:
            logger.warning("Could not create a vector store collection: %s", failure_tag(exc))
            await self._discard(database, collection, workspace_id)
            raise VectorDatabaseUnavailableError(failure_reason(exc)) from None
        except BaseException:
            await self._discard(database, collection, workspace_id)
            raise

    async def _discard(
        self,
        database: ResolvedDatabase,
        collection: str,
        workspace_id: uuid.UUID,
        *,
        store_id: str | None = None,
    ) -> None:
        """A drop that cannot be confirmed is logged with the collection's name and location, never
        an address or a key.
        """

        async def discard() -> None:
            ends = asyncio.get_running_loop().time() + CLEANUP_SECONDS
            if store_id is not None:
                try:
                    async with asyncio.timeout_at(ends):
                        recorded = await self._store_recorded(store_id, workspace_id)
                except Exception:
                    logger.warning(
                        "Kept vector store collection %s of workspace %s: whether a store owns it is unknown",
                        collection,
                        workspace_id,
                    )
                    return
                if recorded:
                    return
            await self._drop_quietly(database, collection, workspace_id, ends=ends)

        await asyncio.shield(discard())

    async def _store_recorded(self, store_id: str, workspace_id: uuid.UUID) -> bool:
        async with self._uow:
            return await self._repos.stores.managed(store_id, workspace_id) is not None

    async def _drop_quietly(
        self, database: ResolvedDatabase, collection: str, workspace_id: uuid.UUID, *, ends: float
    ) -> None:
        try:
            async with self._opened(database, ends=ends) as client:
                await client.drop_collection(collection)
        except (AnyVectorError, ValueError, TimeoutError) as exc:
            where = (
                "the deployment's shared database"
                if database.connection_id is None
                else f"connection {database.connection_id}"
            )
            logger.warning(
                "Vector store collection %s of workspace %s was left behind on %s (provider %s) and should be "
                "dropped: %s",
                collection,
                workspace_id,
                where,
                database.provider,
                failure_tag(exc),
            )


async def adopt_operator_database_name(uow: UnitOfWork, config: GatewayConfig) -> None:
    address, name = operator_address(config), config.vector_store_database_name
    if address is None or name is None:
        return
    provider, url = address
    if fixed_address(provider) is not None:
        return
    async with uow:
        moved = await VectorStoreRepositories.on(uow).stores.rename_operator_database(
            operator_identity(provider, url), operator_identity(provider, url, name)
        )
    logger.info("Vector stores recorded by the shared database's URL moved to its name %s at startup: %d", name, moved)


async def warn_of_another_account(uow: UnitOfWork, config: GatewayConfig, databases: VectorDatabaseOpener) -> None:
    """At a hosted provider the address stays the same when the deployment's key is changed to another account's."""
    address = operator_address(config)
    if address is None or fixed_address(address[0]) is None:
        return
    database = operator_database(config)
    assert database.operator_identity is not None
    async with uow:
        names = await VectorStoreRepositories.on(uow).stores.collections_on_operator_database(
            database.operator_identity, limit=_COLLECTIONS_CHECKED
        )
    if not names:
        return
    try:
        async with opened(databases, database, deadline=STARTUP_CHECK_SECONDS) as client:
            for name in names:
                try:
                    await client.describe_collection(name)
                except NotFoundError:
                    continue
                return
    except (AnyVectorError, ValueError, TimeoutError) as exc:
        logger.warning("Could not check the deployment's vector database key: %s", failure_reason(exc))
        return
    logger.warning(
        "The deployment's %s key finds none of the vector stores recorded on %s. If it is for another account, set "
        "vector_store_database_name to another value, or put the former key back.",
        database.provider,
        config.vector_store_database_name,
    )


__all__ = [
    "PageRequest",
    "adopt_operator_database_name",
    "warn_of_another_account",
    "ReadableFiles",
    "StoreCaller",
    "VectorStoreService",
    "WorkspaceChecks",
]
