"""The vector-stores use cases: a workspace's database connection, and stores and their files in OpenAI's shapes.

Every network call to the tenant's database runs outside a Unit of Work block,
so no pooled database connection waits on somebody else's server. A delete
reaches the tenant's database first and drops Otari's rows only once it has
answered, so a failure leaves the rows to retry from and no chunk without one.
"""

import asyncio
import uuid
from collections.abc import Awaitable, Callable, Iterable, Sequence
from contextlib import AbstractAsyncContextManager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, ClassVar, Literal, Protocol
from urllib.parse import urlsplit, urlunsplit

from any_vector import (
    AnyVector,
    AnyVectorError,
    Capability,
    DimensionMismatchError,
    DistanceMismatchError,
    NotFoundError,
    and_,
    eq,
    in_,
)
from gateway.core.config import GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.organizations_exceptions import WorkspaceNotFoundError
from gateway.exceptions.shared_exceptions import SecretBoxUnavailableTenancyError
from gateway.exceptions.vector_stores_exceptions import (
    ConnectionChangedError,
    ConnectionChangeRefusedError,
    ConnectionInUseError,
    ConnectionNotSavedError,
    EmbeddingModelChangeRefusedError,
    EmbeddingModelRequiredError,
    FileReadingRequiredError,
    ForgottenVectorStoreNotFoundError,
    InferenceRequiredError,
    NoVectorDatabaseError,
    SharedDatabaseForgetRefusedError,
    VectorDatabaseConnectionNotFoundError,
    VectorDatabaseSettingRefusedError,
    VectorDatabaseUnavailableError,
    VectorStoreFileAlreadyAttachedError,
    VectorStoreFileNotFoundError,
    VectorStoreNotFoundError,
    VectorStoresDisabledError,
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
    collection_name_for,
    new_vector_store_id,
)
from gateway.repositories.vector_stores import (
    ConnectionAlreadyStored,
    FileAlreadyAttached,
    FileTally,
    PageCut,
    StoreGone,
    VectorStoreRepositories,
    WorkspaceGone,
)
from gateway.schemas.vector_stores import (
    ExpiresAfter,
    FileCounts,
    ForgottenVectorStoreList,
    ForgottenVectorStorePublic,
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
    OPERATION_SECONDS,
    SECRET_LABEL,
    ResolvedDatabase,
    VectorDatabaseOpener,
    failure_reason,
    failure_tag,
    opened,
    operator_database,
    operator_identity,
    tenant_database,
)
from gateway.services.vector_stores._ingestion import GENERATION_KEY
from gateway.services.web_retrieval_network import RetrievalTargetError, validate_retrieval_target

# The metadata key every chunk carries, which a file's deletion filters on.
FILE_ID_KEY = "file_id"

# What a change of database or key resets: a test of the old one says nothing about the new.
_NO_PROBE: dict[str, Any] = {
    "last_probe_at": None,
    "last_probe_ok": None,
    "last_probe_error": None,
    "capabilities": None,
}

# Seconds the lookup of an address a tenant typed may take before it is refused.
ADDRESS_CHECK_SECONDS = 10.0

# The probe failures recorded when the stored key cannot be read back: it does not open, or the deployment has
# no secret key to open it with.
_KEY_UNREADABLE = "key_unreadable"
_DEPLOYMENT_KEY_MISSING = "secret_key_unavailable"


# Lock order. Every transaction here that holds more than one lock takes them in
# this order, the one account deletion and workspace deletion use, so no two
# wait on each other: organization, identity, workspace, connection, store,
# file. A row written with a foreign key holds a lock on the row it references,
# so inserting a store counts as taking the workspace: a path that locks the
# connection and then inserts one takes the workspace first.
#
# - connection PUT, PATCH, DELETE and the probe's save: organization, identity,
#   workspace (the access recheck), then connection; a new connection is
#   inserted under the workspace.
# - forget: organization, identity, workspace (the recheck), store, then the
#   record inserted under the workspace.
# - store create: workspace, connection, then the store and its files inserted.
# - store update, attach (a resume included): store, then its files and jobs.
# - the ingestion worker (``_ingestion``): store (FOR KEY SHARE, which a store
#   delete waits on and a store update does not), file, then job; its retention
#   sweep: file, then job; recording a collection it created: the store alone.
# - file update: the attachment alone (its store is read, not locked).
# - file remove: the attachment, held while its chunk ids and jobs are read and
#   it is deleted.
# - store delete, adoption: one kind of row each (the store with its files by
#   cascade).
#
# Authority. A manager-only write (every connection write, the probe's save,
# forget) asks the management rule again inside its own transaction, under
# those locks, so a manager demoted or deleted after the first check cannot
# commit. A store route is authorized by its key's scopes, checked once when
# the key authenticates, as every other key-authenticated write in the gateway
# is: a key revoked mid-request finishes that request and is refused by the next.


class WorkspaceChecks(Protocol):
    """The tenancy checks a connection route needs, handed in so this domain imports no tenancy internals."""

    async def resolve_visible_workspace(self, *, user: User, workspace_id: uuid.UUID) -> Workspace: ...

    async def require_workspace_management_access(self, *, user: User, workspace: Workspace) -> None: ...

    async def lock_and_recheck_management(
        self, *, user_id: uuid.UUID, workspace_id: uuid.UUID, organization_id: uuid.UUID
    ) -> None: ...

    async def lock_workspace(self, workspace_id: uuid.UUID) -> None: ...


@dataclass(frozen=True)
class _Manager:
    """Who writes a connection and where, as plain ids read once, so a released session cannot expire them."""

    user_id: uuid.UUID
    workspace_id: uuid.UUID
    organization_id: uuid.UUID

    @classmethod
    def of(cls, user: User, workspace: Workspace) -> "_Manager":
        return cls(user_id=user.id, workspace_id=workspace.id, organization_id=workspace.organization_id)


class ReadableFiles(Protocol):
    """The files domain's answer to whether a caller is served a stored file; ``FileService`` is one."""

    async def stored_file(self, file_id: str, scope: FileScope) -> Any:
        """Return the file, or raise the files domain's not-found error."""
        ...


AddressCheck = Callable[[str], Awaitable[None]]


def could_be_an_id(value: str) -> bool:
    """Whether ``value`` could be a store or file ID at all, by the Files API's rule for its IDs.

    PostgreSQL refuses a NUL in a text parameter, so a value that fails this
    is answered as the missing ID it is, before it reaches a query.
    """
    return could_name_a_file(value)


async def check_public_address(api_base: str) -> None:
    """Refuse an address a tenant typed unless it reaches public addresses alone.

    Raises:
        VectorDatabaseSettingRefusedError: it is malformed or reaches a private, loopback or metadata address.
    """
    try:
        await validate_retrieval_target(api_base)
    except RetrievalTargetError as exc:
        raise VectorDatabaseSettingRefusedError("api_base", f"must reach a public address: {exc}") from None


@dataclass(frozen=True)
class StoreCaller:
    """Who a vector store request acts for: the key's workspace, the user whose files it may attach, and
    whether it may read files at all, which attaching needs since search will hand a file's text back.

    ``api_key_id`` is the key a file it attaches is ingested on behalf of: the
    embedding calls are billed to it as its own calls would be, which is why
    attaching also needs ``may_run_inference``. ``client_country`` is the
    request's country, which those calls are checked against later.
    """

    workspace_id: uuid.UUID
    user_id: str
    may_read_files: bool
    api_key_id: str | None = None
    may_run_inference: bool = True
    client_country: str | None = None

    @property
    def file_scope(self) -> FileScope:
        """The files this caller may attach: its own, in its key's workspace, as the Files API serves them."""
        return FileScope(user_id=self.user_id, workspace_id=self.workspace_id)


@dataclass(frozen=True)
class PageRequest:
    """OpenAI's list parameters."""

    DEFAULT_LIMIT: ClassVar[int] = 20
    MAX_LIMIT: ClassVar[int] = 100

    limit: int = DEFAULT_LIMIT
    order: Literal["asc", "desc"] = "desc"
    after: str | None = None
    before: str | None = None


def _now() -> datetime:
    return datetime.now(UTC)


def _counts(tally: FileTally) -> FileCounts:
    counts = FileCounts(**{status: tally.by_status.get(status, 0) for status in VectorStoreFileStatus})
    counts.total = sum(tally.by_status.values())
    return counts


def _expiry(expires_after: ExpiresAfter | None, last_active_at: datetime) -> datetime | None:
    return None if expires_after is None else last_active_at + timedelta(days=expires_after.days)


def _activity(store: VectorStore, now: datetime) -> dict[str, Any]:
    """A store's activity stamp, and the expiry that runs from it."""
    expires_after = None if store.expires_after is None else ExpiresAfter.model_validate(store.expires_after)
    return {"last_active_at": now, "expires_at": _expiry(expires_after, now)}


def _probed(row: VectorDatabaseConnection) -> tuple[uuid.UUID, int, str, str, str | None]:
    """What a connection test answers for: the connection row, its revision, its database and its key.

    The id, so a test cannot report to a connection deleted and made again at
    the same address; the revision, which every change that forgets the last
    test bumps, so it cannot report to one moved away and back either.
    """
    return row.id, row.revision, row.provider, row.api_base, row.encrypted_api_key


def _no_probe(row: VectorDatabaseConnection | None) -> dict[str, Any]:
    """The values that forget a connection's last test, and the revision that marks it forgotten."""
    return {**_NO_PROBE, "revision": 0 if row is None else row.revision + 1}


# A key shorter than this shows no suffix, so the four characters shown are never more than a fifth of it.
_SHORTEST_KEY_SHOWN = 20


def _last4(api_key: str | None) -> str | None:
    """The key's last four characters, or None when the key is too short for four to be a small part of it."""
    if not api_key or len(api_key) < _SHORTEST_KEY_SHOWN:
        return None
    return api_key[-4:]


def _check_provider(provider: str) -> None:
    supported = AnyVector.get_supported_providers()
    if provider not in supported:
        raise VectorDatabaseSettingRefusedError("provider", f"must be one of {', '.join(supported)}")


def _check_url(api_base: str) -> None:
    """Refuse an address that is not a URL at all, such as ``https://[``, with the usual 400."""
    try:
        parts = urlsplit(api_base)
        parts.port  # noqa: B018 - reading it is the check: a malformed port raises here
    except ValueError:
        raise VectorDatabaseSettingRefusedError("api_base", "must be a valid URL") from None
    if not parts.scheme or not parts.hostname:
        raise VectorDatabaseSettingRefusedError("api_base", "must be a valid URL")
    if parts.query or parts.fragment or api_base.rstrip().endswith(("?", "#")):
        # A path prefix is fine; a query or fragment has no place in a base other paths are added to.
        raise VectorDatabaseSettingRefusedError("api_base", "must not have a query string or fragment")


def _require_tls_for_key(api_base: str, has_key: bool) -> None:
    """A tenant's database gets its key only over https, so the key never travels in the clear."""
    if has_key and urlsplit(api_base).scheme.lower() != "https":
        raise VectorDatabaseSettingRefusedError("api_base", "must use https when an api_key is set")


def _without_secrets(api_base: str) -> str:
    """``api_base`` without its query, fragment or user info, any of which may carry a credential."""
    parts = urlsplit(api_base)
    netloc = parts.netloc.rpartition("@")[2]
    return urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def _encrypted(api_key: str | None) -> str | None:
    if not api_key:
        return None
    try:
        return encrypt_secret(api_key)
    except SecretBoxUnavailableError:
        raise SecretBoxUnavailableTenancyError(SECRET_LABEL) from None


class VectorStoreService:
    """A workspace's vector database connection, and its vector stores and their files.

    Built with the domain's repositories on the request's Unit of Work, the
    tenancy checks, the files domain's readability check, the deployment's
    config (the database an operator configured), the opener that reaches a
    database, and the check a tenant's address must pass.
    """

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

    # The connection.

    async def get_connection(self, *, user: User, workspace_id: uuid.UUID) -> VectorDatabaseConnectionPublic:
        """The workspace's connection. Any member who sees the workspace may read it; the key is never shown."""
        workspace = await self._workspaces.resolve_visible_workspace(user=user, workspace_id=workspace_id)
        async with self._uow:
            row = await self._repos.connections.for_workspace(workspace.id)
            if row is None:
                raise VectorDatabaseConnectionNotFoundError
            return VectorDatabaseConnectionPublic.of(row)

    async def put_connection(
        self, *, user: User, workspace_id: uuid.UUID, request: VectorDatabaseConnectionWrite
    ) -> VectorDatabaseConnectionPublic:
        """Connect the workspace's database, or replace its connection while no store uses it."""
        manager = _Manager.of(user, await self._managed_workspace(user, workspace_id))
        _check_provider(request.provider)
        _check_url(request.api_base)
        _require_tls_for_key(request.api_base, request.api_key is not None)
        await self._checked_address(request.api_base)
        values: dict[str, Any] = {
            "provider": request.provider,
            "api_base": request.api_base,
            "encrypted_api_key": _encrypted(request.api_key),
            "last4": _last4(request.api_key),
            "default_embedding_model": request.default_embedding_model,
            "default_embedding_dimension": request.default_embedding_dimension,
            **_NO_PROBE,
        }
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
                if (row.provider, row.api_base) != (request.provider, request.api_base):
                    await self._refuse_move_in_use(row)
                row = await self._repos.connections.change(row, {**values, **_no_probe(row)})
            return VectorDatabaseConnectionPublic.of(row)

    async def update_connection(
        self, *, user: User, workspace_id: uuid.UUID, request: VectorDatabaseConnectionUpdate
    ) -> VectorDatabaseConnectionPublic:
        """Change the fields sent. A move to another database needs no store on it, and its key again."""
        manager = _Manager.of(user, await self._managed_workspace(user, workspace_id))
        sent = request.model_fields_set
        if "provider" in sent:
            if request.provider is None:
                raise VectorDatabaseSettingRefusedError("provider", "cannot be cleared")
            _check_provider(request.provider)
        if "api_base" in sent:
            if request.api_base is None:
                raise VectorDatabaseSettingRefusedError("api_base", "cannot be cleared")
            _check_url(request.api_base)
            await self._checked_address(request.api_base)
        async with self._uow:
            await self._still_managing(manager)
            row = await self._repos.connections.for_workspace_locked(manager.workspace_id)
            if row is None:
                raise VectorDatabaseConnectionNotFoundError
            values: dict[str, Any] = {}
            moves = ("provider" in sent and request.provider != row.provider) or (
                "api_base" in sent and request.api_base != row.api_base
            )
            if moves:
                await self._refuse_move_in_use(row)
                if row.encrypted_api_key is not None and "api_key" not in sent:
                    raise VectorDatabaseSettingRefusedError(
                        "api_key", "must be sent again with a new api_base, since the next call sends it there"
                    )
                values.update(
                    provider=request.provider if "provider" in sent else row.provider,
                    api_base=request.api_base if "api_base" in sent else row.api_base,
                    **_no_probe(row),
                )
            _require_tls_for_key(
                request.api_base if "api_base" in sent and request.api_base is not None else row.api_base,
                request.api_key is not None if "api_key" in sent else row.encrypted_api_key is not None,
            )
            if "api_key" in sent:
                values.update(
                    encrypted_api_key=_encrypted(request.api_key), last4=_last4(request.api_key), **_no_probe(row)
                )
            for field in ("default_embedding_model", "default_embedding_dimension"):
                if field in sent:
                    values[field] = getattr(request, field)
            # The dimension belongs to the model: a new model without one leaves it unknown, so a store on it
            # creates its collection once its first file says how wide the vectors are, never at the old width.
            if (
                "default_embedding_model" in sent
                and request.default_embedding_model != row.default_embedding_model
                and "default_embedding_dimension" not in sent
            ):
                values["default_embedding_dimension"] = None
            if values:
                row = await self._repos.connections.change(row, values)
            return VectorDatabaseConnectionPublic.of(row)

    async def delete_connection(self, *, user: User, workspace_id: uuid.UUID) -> None:
        """Remove the workspace's connection. Refused while a store keeps its chunks in that database."""
        manager = _Manager.of(user, await self._managed_workspace(user, workspace_id))
        async with self._uow:
            await self._still_managing(manager)
            row = await self._repos.connections.for_workspace_locked(manager.workspace_id)
            if row is None:
                raise VectorDatabaseConnectionNotFoundError
            in_use = await self._repos.stores.count_on_connection(row.id)
            if in_use:
                raise ConnectionInUseError(in_use)
            await self._repos.connections.remove(row)

    async def test_connection(self, *, user: User, workspace_id: uuid.UUID) -> VectorDatabaseConnectionPublic:
        """Ask the database what it can do, and record the answer on the connection.

        A database that cannot be reached is a test that failed, not an error:
        the answer is 200 with ``last_probe.ok`` false and the failure's kind.
        """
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
            # A connection changed while it was tested keeps its own state: the answer was about another database.
            if _probed(row) == probed:
                row = await self._repos.connections.record_probe(
                    row, at=_now(), ok=ok, error=error, capabilities=capabilities
                )
            return VectorDatabaseConnectionPublic.of(row)

    # Stores.

    async def create_store(self, caller: StoreCaller, request: VectorStoreCreateRequest) -> VectorStoreObject:
        """Create a store pinned to an embedding model, and its collection when the dimension is known.

        The collection is created before the row, so a store that exists has
        somewhere to write. The row is written under a lock on the connection,
        re-read to be the one the collection was made on. Any failure once the
        collection may exist (a later step of its creation, the connection
        moving, the row's write, or the request being cancelled) drops it again,
        unless the store's row turns out to have committed after all.
        """
        async with self._uow:
            connection = await self._repos.connections.for_workspace(caller.workspace_id)
            database = self._database_for(connection)
            if connection is None:
                await self._adopt_name(database)
            default_model, default_dimension = self._defaults(connection)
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
            return await self._record_store(caller, request, database, store_id, collection, model, dimension, now)
        except BaseException:
            # Cancellation included: a collection no committed store names would be found by nobody.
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
                # Workspace before connection: see the lock order above.
                await self._workspaces.lock_workspace(caller.workspace_id)
                current = await self._repos.connections.for_workspace_locked(caller.workspace_id)
                if current is None or (current.id, current.provider, current.api_base) != (
                    database.connection_id,
                    database.provider,
                    database.api_base,
                ):
                    raise ConnectionChangedError
            row = await self._repos.stores.add(
                id=store_id,
                workspace_id=caller.workspace_id,
                connection_id=database.connection_id,
                operator_database=database.operator_identity,
                name=request.name,
                metadata_=dict(request.metadata or {}),
                expires_after=None if request.expires_after is None else request.expires_after.model_dump(),
                expires_at=_expiry(request.expires_after, now),
                last_active_at=now,
                collection_name=collection,
                collection_created=dimension is not None,
                embedding_model=model,
                embedding_dimension=dimension,
                embedding_dimension_requested=request.embedding_dimension is not None,
            )
            chunking = resolved_chunking(request.chunking_strategy)
            for file_id in dict.fromkeys(request.file_ids or ()):
                await self._attach(row.id, file_id, chunking=chunking, attributes=None, caller=caller)
            return await self._public_store(row)

    async def list_stores(self, caller: StoreCaller, page: PageRequest) -> VectorStoreList:
        """One page of the workspace's stores, in OpenAI's list shape."""
        async with self._uow:
            cut = PageCut(
                limit=page.limit,
                ascending=page.order == "asc",
                after=await self._store_cursor(page.after, caller),
                before=await self._store_cursor(page.before, caller),
            )
            rows = list(await self._repos.stores.page(caller.workspace_id, cut))
            has_more = len(rows) > page.limit
            rows = rows[: page.limit]
            if not cut.reads_forward:
                rows.reverse()
            tallies = await self._repos.files.tallies([row.id for row in rows])
            now = _now()
            data = [
                VectorStoreObject.of(
                    row, counts=_counts(tallies[row.id]), usage_bytes=tallies[row.id].usage_bytes, now=now
                )
                for row in rows
            ]
        return VectorStoreList(
            data=data,
            first_id=data[0].id if data else None,
            last_id=data[-1].id if data else None,
            has_more=has_more,
        )

    async def get_store(self, caller: StoreCaller, store_id: str) -> VectorStoreObject:
        async with self._uow:
            return await self._public_store(await self._store(caller, store_id))

    async def update_store(
        self, caller: StoreCaller, store_id: str, request: VectorStoreUpdateRequest
    ) -> VectorStoreObject:
        """Change a store's name, metadata or expiry. Its embedding model is refused, not ignored."""
        sent = request.model_fields_set
        if "embedding_model" in sent or "embedding_dimension" in sent:
            raise EmbeddingModelChangeRefusedError
        async with self._uow:
            # Locked, so the expiry written is computed from the policy that stays: one changed meanwhile is
            # either seen here or waits for this write.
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
            row = await self._repos.stores.change(row, values)
            return await self._public_store(row)

    async def delete_store(self, caller: StoreCaller, store_id: str) -> VectorStoreDeleted:
        """Drop the store's collections in the tenant's database (a re-index's too), then the store and its rows.

        A store with no recorded collection is deleted whether or not its
        database answers. Ingestion may still have created that collection
        without recording it (a create whose answer was lost, or a worker that
        stopped before recording it), so once the row is gone it is dropped too,
        best effort, wherever the database resolves. So is a recorded one: a
        worker that found none recorded may create it again before the row goes.
        A collection recorded only after the first look is dropped before the
        row goes, as one recorded from the start is.
        """
        async with self._uow:
            row = await self._store(caller, store_id)
            collections = [row.collection_name] if row.collection_created else []
            if row.next_index_version is not None:
                collections.append(collection_name_for(row.id, row.next_index_version))
            unrecorded = None if row.collection_created else row.collection_name
            database = await self._database_of_store(row) if collections else None
            if database is None and row.connection_id is None:
                await self._adopt_operator_name()
            if database is None and unrecorded is not None:
                # Unresolvable now, the store is still deleted; ``unrecorded`` stays, so a collection recorded
                # meanwhile (its key repaired, say) is resolved and dropped below before the row goes.
                with suppress(NoVectorDatabaseError, VectorDatabaseUnavailableError):
                    database = await self._database_of_store(row)
        if collections and database is not None:
            try:
                async with self._opened(database, deadline=OPERATION_SECONDS) as client:
                    for collection in collections:
                        await client.drop_collection(collection)
            except (AnyVectorError, ValueError, TimeoutError) as exc:
                logger.warning("Could not drop the collection of vector store %s: %s", store_id, failure_tag(exc))
                raise VectorDatabaseUnavailableError(failure_reason(exc)) from None
        async with self._uow:
            current = await self._repos.stores.in_workspace_locked(store_id, caller.workspace_id)
            if current is not None and current.collection_created and unrecorded is not None:
                # Recorded since the first look, so it may hold chunks: dropped before the row goes, or the
                # deletion fails and the store stays.
                database = await self._database_of_store(current)
            elif current is not None:
                await self._repos.stores.remove(current)
                current = None
        if current is not None and database is not None and unrecorded is not None:
            try:
                async with self._opened(database, deadline=OPERATION_SECONDS) as client:
                    await client.drop_collection(unrecorded)
            except (AnyVectorError, ValueError, TimeoutError) as exc:
                logger.warning("Could not drop the collection of vector store %s: %s", store_id, failure_tag(exc))
                raise VectorDatabaseUnavailableError(failure_reason(exc)) from None
            async with self._uow:
                again = await self._repos.stores.in_workspace_locked(store_id, caller.workspace_id)
                if again is not None:
                    await self._repos.stores.remove(again)
        if database is not None:
            ends = asyncio.get_running_loop().time() + CLEANUP_SECONDS
            for collection in [*collections, *([unrecorded] if unrecorded is not None else [])]:
                await self._drop_quietly(database, collection, caller.workspace_id, ends=ends)
        return VectorStoreDeleted(id=store_id)

    async def forget_store(self, *, user: User, workspace_id: uuid.UUID, store_id: str) -> ForgottenVectorStorePublic:
        """Remove Otari's records of a store without reaching its database, and record where its chunks may remain.

        For a store whose database is gone for good, which ``delete_store`` can
        never delete. The store, its files, chunk ids and jobs go; the record
        stays, naming the connection and every collection the store had.
        Refused for a store on the deployment's own database while that is still
        the one configured (by name, else by URL), reachable or not: a forgotten
        store would leave its chunks among other tenants' in a shared database.
        The store is deleted instead, once the database answers. Once the
        operator has configured a database under another identity, the store
        can be deleted nowhere and is forgotten like any other.
        Workspace owners and admins only. Nothing here
        dials the database. The store's row is locked, so of two forgets at once
        the second finds it gone.
        """
        manager = _Manager.of(user, await self._managed_workspace(user, workspace_id))
        if not could_be_an_id(store_id):
            raise VectorStoreNotFoundError
        async with self._uow:
            # Holds the workspace before the store, since the record is inserted under it: see the lock order above.
            await self._still_managing(manager)
            store = await self._repos.stores.in_workspace_locked(store_id, manager.workspace_id)
            if store is None:
                raise VectorStoreNotFoundError
            collections = [store.collection_name] if store.collection_created else []
            if store.next_index_version is not None:
                collections.append(collection_name_for(store.id, store.next_index_version))
            where: dict[str, Any]
            if store.connection_id is None:
                if self._on_configured_operator_database(store.operator_database):
                    raise SharedDatabaseForgetRefusedError
                # The operator has configured another database since: the address stays the operator's to know.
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
                    "api_base": _without_secrets(connection.api_base),
                }
            record = await self._repos.forgotten.add(
                workspace_id=manager.workspace_id,
                vector_store_id=store.id,
                vector_store_name=store.name,
                collection_names=collections,
                forgotten_by=str(manager.user_id),
                **where,
            )
            await self._repos.stores.remove(store)
            logger.info(
                "Vector store %s forgotten in workspace %s by user %s", store_id, manager.workspace_id, manager.user_id
            )
            return ForgottenVectorStorePublic.of(record)

    async def list_forgotten(
        self, *, user: User, workspace_id: uuid.UUID, page: PageRequest
    ) -> ForgottenVectorStoreList:
        """One page of the records forgotten stores left in a workspace. Any member who sees the workspace."""
        workspace = await self._workspaces.resolve_visible_workspace(user=user, workspace_id=workspace_id)
        return await self._forgotten_page(workspace.id, page)

    async def list_all_forgotten(
        self, page: PageRequest, *, workspace_id: uuid.UUID | None
    ) -> ForgottenVectorStoreList:
        """One page of every workspace's records, deleted workspaces' included. The deployment's operator only.

        The caller has been authorized as the operator already; nothing here narrows by tenant.
        """
        return await self._forgotten_page(workspace_id, page)

    async def _forgotten_page(self, workspace_id: uuid.UUID | None, page: PageRequest) -> ForgottenVectorStoreList:
        async with self._uow:
            cut = PageCut(
                limit=page.limit,
                ascending=page.order == "asc",
                after=await self._forgotten_cursor(page.after, workspace_id),
                before=await self._forgotten_cursor(page.before, workspace_id),
            )
            rows = list(await self._repos.forgotten.page(workspace_id, cut))
        has_more = len(rows) > page.limit
        rows = rows[: page.limit]
        if not cut.reads_forward:
            rows.reverse()
        data = [ForgottenVectorStorePublic.of(row) for row in rows]
        return ForgottenVectorStoreList(
            data=data,
            first_id=str(data[0].id) if data else None,
            last_id=str(data[-1].id) if data else None,
            has_more=has_more,
        )

    async def _forgotten_cursor(
        self, record_id: str | None, workspace_id: uuid.UUID | None
    ) -> tuple[datetime, uuid.UUID] | None:
        if record_id is None:
            return None
        try:
            parsed = uuid.UUID(record_id)
        except ValueError:
            raise ForgottenVectorStoreNotFoundError from None
        cursor = await self._repos.forgotten.cursor_of(parsed, workspace_id)
        if cursor is None:
            raise ForgottenVectorStoreNotFoundError
        return cursor

    # Files.

    async def attach_file(
        self, caller: StoreCaller, store_id: str, request: VectorStoreFileCreateRequest
    ) -> VectorStoreFileObject:
        """Attach a file the caller may read: an ``in_progress`` row and a queued ingestion job, which the
        ingestion worker picks up. A failed file attached again as it was resumes instead (see ``_attach``).
        """
        self._require_file_reading(caller)
        self._require_inference(caller)
        async with self._uow:
            await self._store(caller, store_id)
        await self._readable_files().stored_file(request.file_id, caller.file_scope)
        async with self._uow:
            store = await self._store(caller, store_id, lock=True)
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
        """Replace an attached file's attributes, as Otari records them."""
        async with self._uow:
            store = await self._store(caller, store_id)
            # Locked, so a removal and new attachment of the same file meanwhile is not the one changed here.
            row = await self._attached(store.id, file_id, lock=True)
            row = await self._repos.files.change(row, {"attributes": request.attributes})
            return VectorStoreFileObject.of(row)

    async def remove_file(self, caller: StoreCaller, store_id: str, file_id: str) -> VectorStoreFileDeleted:
        """Delete the file's chunks in the tenant's database, then its row, chunk ids and jobs.

        Deletes by filter on ``file_id`` where the database can, and by the
        recorded chunk ids otherwise. The file itself stays in the Files API.
        An ingestion batch can land between that delete and the row's removal;
        once the row is gone, a second, best-effort delete reaches what this
        attachment's jobs wrote meanwhile (see ``_delete_late_chunks``).
        """
        async with self._uow:
            store = await self._store(caller, store_id)
            found = await self._attached(store.id, file_id)
            attached_at = found.created_at
            collection = store.collection_name if store.collection_created else None
            database = await self._database_of_store(store) if collection is not None else None
            if database is None and store.connection_id is None:
                await self._adopt_operator_name()
            chunk_ids, first_generations = await self._recorded(store.id, file_id, found, attached_at)
        if database is not None and collection is not None:
            await self._delete_chunks(database, collection, file_id, chunk_ids, first_generations)
        late: tuple[ResolvedDatabase, str] | None = None
        async with self._uow:
            # Held, so an ingestion write either recorded its chunks before this reads them or finds the row gone.
            held = await self._repos.files.in_store_locked(store_id, file_id)
            recorded, generations = await self._recorded(store_id, file_id, held, attached_at)
            if held is not None and held.created_at == attached_at and (database is None or collection is None):
                # Read again, fresh: ingestion may have created the collection since the first look.
                current = await self._repos.stores.by_id(store_id)
                if current is not None and current.workspace_id == caller.workspace_id and current.collection_created:
                    # Unresolvable now, the removal fails and the rows stay, so the chunks are not left unrecorded.
                    late = (await self._database_of_store(current), current.collection_name)
            if late is None:
                # Only the attachment found above: one made again meanwhile is not this request's to remove.
                await self._repos.files.remove_attached_at(store_id, file_id, attached_at)
        if late is not None:
            # The first delete never reached this collection, so it is done now, before the rows go; when it
            # fails, the removal does and the rows stay for the next try to find.
            database, collection = late
            await self._delete_chunks(database, collection, file_id, recorded, generations)
            async with self._uow:
                held = await self._repos.files.in_store_locked(store_id, file_id)
                recorded, generations = await self._recorded(store_id, file_id, held, attached_at)
                await self._repos.files.remove_attached_at(store_id, file_id, attached_at)
        if database is not None and collection is not None and generations:
            await self._delete_late_chunks(database, collection, file_id, sorted(generations), recorded)
        return VectorStoreFileDeleted(id=file_id)

    # Helpers.

    async def _recorded(
        self, store_id: str, file_id: str, held: VectorStoreFile | None, attached_at: datetime
    ) -> tuple[list[str], set[str]]:
        """Every chunk id and generation the attachment made at ``attached_at`` recorded, or none once it is gone.

        Every id, not only those recorded since a first delete: a point written again under an id deleted then
        is back.
        """
        if held is None or held.created_at != attached_at:
            return [], set()
        recorded = list(await self._repos.chunks.ids_for_file(store_id, file_id))
        generations = {
            *(str(g) for g in await self._repos.chunks.generations_for_file(store_id, file_id)),
            *(str(job.generation) for job in await self._repos.jobs.for_file(store_id, file_id)),
        }
        return recorded, generations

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
        """A client of ``database`` for one operation, bounded as ``opened`` says."""
        return opened(self._databases, database, deadline=deadline, ends=ends, close_within=CLOSE_SECONDS)

    async def _still_managing(self, manager: _Manager) -> None:
        """Inside the write: hold the caller's organization, identity and workspace, and check access again.

        Between the first check and this write the caller's account may have
        been deleted, which clears the credentials of the workspaces it left to
        nobody; this makes the write and that deletion take turns.
        """
        await self._workspaces.lock_and_recheck_management(
            user_id=manager.user_id, workspace_id=manager.workspace_id, organization_id=manager.organization_id
        )

    async def _checked_address(self, api_base: str) -> None:
        """Check the address a tenant typed, with no transaction held open and a bound on the lookup.

        The lookup is a DNS query that can take long, so the authorization
        reads before it are committed first; the connection is read again,
        locked, once it is done.
        """
        if not await self._uow.release():
            raise ConnectionNotSavedError
        try:
            async with asyncio.timeout(ADDRESS_CHECK_SECONDS):
                await self._check_address(api_base)
        except TimeoutError:
            raise VectorDatabaseSettingRefusedError("api_base", "could not be resolved in time") from None

    async def _refuse_move_in_use(self, row: VectorDatabaseConnection) -> None:
        if await self._repos.stores.count_on_connection(row.id):
            raise ConnectionChangeRefusedError

    async def _store(self, caller: StoreCaller, store_id: str, *, lock: bool = False) -> VectorStore:
        if not could_be_an_id(store_id):
            raise VectorStoreNotFoundError
        stores = self._repos.stores
        row = await (
            stores.in_workspace_locked(store_id, caller.workspace_id)
            if lock
            else stores.in_workspace(store_id, caller.workspace_id)
        )
        if row is None:
            raise VectorStoreNotFoundError
        return row

    async def _attached(self, store_id: str, file_id: str, *, lock: bool = False) -> VectorStoreFile:
        if not could_be_an_id(file_id):
            raise VectorStoreFileNotFoundError
        files = self._repos.files
        row = await (files.in_store_locked(store_id, file_id) if lock else files.in_store(store_id, file_id))
        if row is None:
            raise VectorStoreFileNotFoundError
        return row

    async def _store_cursor(self, store_id: str | None, caller: StoreCaller) -> tuple[datetime, str] | None:
        if store_id is None:
            return None
        if not could_be_an_id(store_id):
            raise VectorStoreNotFoundError
        cursor = await self._repos.stores.cursor_of(store_id, caller.workspace_id)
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
        return VectorStoreObject.of(row, counts=_counts(tally), usage_bytes=tally.usage_bytes, now=_now())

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
        """Stage the attachment and its queued job, or, with ``resume``, requeue a failed one that may resume.

        A file whose ingestion failed on something that may pass (a budget, an
        outage) keeps the chunks already embedded and the job's checkpoint;
        attaching it again with no chunking strategy or attributes of its own
        requeues that job, for this caller, so it carries on after them. The
        caller holds the store's lock, so the attachment and then its job are
        locked after it, in the order above.
        """
        existing = await self._repos.files.in_store(store_id, file_id)
        if existing is not None:
            if resume and existing.status == VectorStoreFileStatus.FAILED:
                return await self._resume(store_id, file_id, caller)
            raise VectorStoreFileAlreadyAttachedError
        try:
            row = await self._repos.files.add(
                vector_store_id=store_id,
                file_id=file_id,
                status=VectorStoreFileStatus.IN_PROGRESS,
                chunking_strategy=chunking,
                attributes=attributes,
            )
        except FileAlreadyAttached:
            raise VectorStoreFileAlreadyAttachedError from None
        except StoreGone:
            raise VectorStoreNotFoundError from None
        await self._repos.jobs.enqueue(
            vector_store_id=store_id,
            workspace_id=caller.workspace_id,
            file_id=file_id,
            kind=VectorStoreJobKind.INGEST_FILE,
            api_key_id=caller.api_key_id,
            client_country=caller.client_country,
        )
        return row

    async def _resume(self, store_id: str, file_id: str, caller: StoreCaller) -> VectorStoreFile:
        """Requeue a failed file's job so it carries on after its kept chunks, or refuse as already attached.

        Requeued only as it was read, so the retention sweep deleting its kept
        chunks and this resume cannot both go ahead.
        """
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
        requeued = await self._repos.jobs.requeue_kept(
            job.id,
            attempts=job.attempts,
            kept_until=job.kept_until,
            values={
                "status": VectorStoreJobStatus.QUEUED,
                # Its attempts so far no longer count, and the next claim still gets a number of its own.
                "uncounted_attempts": job.attempts,
                "kept_until": None,
                "run_after": now,
                "claimed_by": None,
                "heartbeat_at": None,
                "last_error": None,
                "api_key_id": caller.api_key_id,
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
        """The embedding model a store gets when it names none, and that model's dimension."""
        if connection is not None and connection.default_embedding_model is not None:
            return connection.default_embedding_model, connection.default_embedding_dimension
        return self._config.vector_store_default_embedding_model, self._config.vector_store_default_embedding_dimension

    def _database_for(self, connection: VectorDatabaseConnection | None) -> ResolvedDatabase:
        """The workspace's own database, else the operator's, else a refusal."""
        if connection is not None:
            return self._tenant_database(connection, use_recorded_capabilities=True)
        return self._operator_database()

    async def _database_of_store(self, store: VectorStore) -> ResolvedDatabase:
        """The database a store was created on: its connection row, or the operator's."""
        if store.connection_id is None:
            try:
                database = self._operator_database()
            except NoVectorDatabaseError:
                # A store that exists is not being created: its database is unavailable, and nothing changes.
                raise VectorDatabaseUnavailableError(
                    "the deployment's vector database is no longer configured"
                ) from None
            await self._adopt_name(database)
            if store.operator_database in (database.operator_identity, database.operator_address_identity):
                return database
            raise VectorDatabaseUnavailableError(
                "the deployment's vector database has changed since this store was created"
            )
        connection = await self._repos.connections.in_workspace(store.connection_id, store.workspace_id)
        if connection is None:  # pragma: no cover - RESTRICT keeps a store's connection while the store exists
            raise NoVectorDatabaseError
        try:
            return self._tenant_database(connection, use_recorded_capabilities=True)
        except SecretBoxUnavailableTenancyError:
            raise VectorDatabaseUnavailableError("the deployment cannot open the stored key") from None

    def _operator_database(self) -> ResolvedDatabase:
        return operator_database(self._config)

    async def _adopt_operator_name(self) -> None:
        """``_adopt_name`` for the operator database as configured, if one is."""
        try:
            database = self._operator_database()
        except NoVectorDatabaseError:
            return
        await self._adopt_name(database)

    async def _adopt_name(self, database: ResolvedDatabase) -> None:
        """Move the stores recorded by the operator database's address to its name.

        Those stores were made before the operator named the database, and that
        address is still the one configured, so they are on it. Recorded by the
        name, a later change of address keeps them. All of them move in one
        statement, whichever store the request is about. Run in the caller's
        Unit of Work, so it commits with the request.
        """
        address, name = database.operator_address_identity, database.operator_identity
        if address is None or name is None or address == name:
            return
        await self._repos.stores.rename_operator_database(address, name)

    def _on_configured_operator_database(self, recorded: str | None) -> bool:
        """Whether a store recorded as ``recorded`` is on the deployment's database as configured now."""
        try:
            database = self._operator_database()
        except NoVectorDatabaseError:
            return False
        return recorded is not None and recorded in (database.operator_identity, database.operator_address_identity)

    def _tenant_database(
        self, connection: VectorDatabaseConnection, *, use_recorded_capabilities: bool
    ) -> ResolvedDatabase:
        return tenant_database(connection, use_recorded_capabilities=use_recorded_capabilities)

    async def _ensure_collection(
        self, database: ResolvedDatabase, collection: str, dimension: int, workspace_id: uuid.UUID
    ) -> None:
        """Create the store's collection with its file index. Whatever fails once it may exist drops it again."""
        try:
            async with self._opened(database, deadline=OPERATION_SECONDS) as client:
                await client.create_collection(
                    collection, dimension=dimension, indexed_keys=[FILE_ID_KEY, GENERATION_KEY]
                )
        except (DimensionMismatchError, DistanceMismatchError) as exc:
            # It was there before this request, so it is not this request's to drop.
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
        """Drop a collection no store will name, unless the store it was made for committed after all.

        ``store_id`` is the store it was made for, when that row may have
        committed. Shielded, so a cancelled request still finishes it. A drop
        that cannot be confirmed is logged with the collection's name and where
        it lives (the workspace, the connection or the deployment's database,
        and the provider; never an address or a key), which is what an operator
        needs to drop it by hand. A log line, not a record: a record would need
        a transaction of its own inside a request already failing, for a rare
        case. The caller's own error is the one returned.
        """

        async def discard() -> None:
            # One budget for the whole cleanup, from before the check whether the store was recorded.
            ends = asyncio.get_running_loop().time() + CLEANUP_SECONDS
            if store_id is not None:
                try:
                    async with asyncio.timeout_at(ends):
                        recorded = await self._store_recorded(store_id, workspace_id)
                except Exception:  # TimeoutError included
                    # Unknown, so keep it: dropping a live store's collection would lose its chunks.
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
            return await self._repos.stores.in_workspace(store_id, workspace_id) is not None

    async def _drop_quietly(
        self, database: ResolvedDatabase, collection: str, workspace_id: uuid.UUID, *, ends: float
    ) -> None:
        """Drop a collection a failed create made, by ``ends`` on the loop's clock.

        A failure here is logged; the caller's error is the one returned.
        """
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

    async def _delete_chunks(
        self,
        database: ResolvedDatabase,
        collection: str,
        file_id: str,
        chunk_ids: Sequence[str],
        generations: Iterable[str],
    ) -> None:
        """Delete one attachment's chunks. A collection that is already gone holds none, which is success.

        By filter on the file and the attachment's generations where the database
        can, so an attachment of the same file made since keeps its chunks; by its
        recorded ids otherwise.

        Only the delete itself may say so: a not-found while asking the database
        what it can do is about the server, not the collection, and fails as
        any other error does.
        """
        try:
            async with self._opened(database, deadline=OPERATION_SECONDS) as client:
                by_filter = Capability.DELETE_BY_FILTER in await client.capabilities()
                try:
                    markers = sorted(generations)
                    if by_filter and markers:
                        await client.delete_where(
                            collection, and_(eq(FILE_ID_KEY, file_id), in_(GENERATION_KEY, markers))
                        )
                    elif not by_filter and chunk_ids:
                        await client.delete(collection, chunk_ids)
                except NotFoundError:
                    return
        except (AnyVectorError, ValueError, TimeoutError) as exc:
            logger.warning("Could not delete the chunks of a vector store file: %s", failure_tag(exc))
            raise VectorDatabaseUnavailableError(failure_reason(exc)) from None

    async def _delete_late_chunks(
        self,
        database: ResolvedDatabase,
        collection: str,
        file_id: str,
        generations: Sequence[str],
        recorded_ids: Sequence[str],
    ) -> None:
        """Best effort, on the cleanup budget: delete what the removed attachment's jobs wrote after the first delete.

        By filter on the file and the attachment's generations where the database
        can, so an attachment of the same file made since keeps its chunks; by
        every id the attachment recorded otherwise, each recorded before it was
        written. The row is already gone, so a failure
        is logged with what an operator needs to find the chunks, not answered.
        """
        try:
            async with self._opened(database, deadline=CLEANUP_SECONDS) as client:
                by_filter = Capability.DELETE_BY_FILTER in await client.capabilities()
                try:
                    if by_filter:
                        await client.delete_where(
                            collection, and_(eq(FILE_ID_KEY, file_id), in_(GENERATION_KEY, list(generations)))
                        )
                    elif recorded_ids:
                        await client.delete(collection, list(recorded_ids))
                except NotFoundError:
                    return
        except (AnyVectorError, ValueError, TimeoutError) as exc:
            logger.warning(
                "Chunks of removed file %s may remain in vector store collection %s: %s",
                file_id,
                collection,
                failure_tag(exc),
            )


async def adopt_operator_database_name(uow: UnitOfWork, config: GatewayConfig) -> None:
    """At startup: move the stores recorded by the configured operator database's address to its name.

    The same move any request on the operator database makes, done once before
    the first request so a named database never waits on one to adopt its stores.
    A store an instance still running without the name records after this is
    moved by the next start, which is why the rollout ends with one.
    """
    provider, url, name = (
        config.vector_store_database_provider,
        config.vector_store_database_url,
        config.vector_store_database_name,
    )
    if provider is None or not url or name is None:
        return
    async with uow:
        moved = await VectorStoreRepositories.on(uow).stores.rename_operator_database(
            operator_identity(provider, url), operator_identity(provider, url, name)
        )
    # Logged even at zero: a start that moved none is how an operator knows no store waits under the URL.
    logger.info("Vector stores recorded by the shared database's URL moved to its name %s at startup: %d", name, moved)


__all__ = [
    "PageRequest",
    "adopt_operator_database_name",
    "ReadableFiles",
    "StoreCaller",
    "VectorStoreService",
    "WorkspaceChecks",
]
