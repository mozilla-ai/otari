"""The files service's error paths, which the HTTP tests cannot reach.

Covers what happens when the store and the row disagree: an upload whose row
will not land, one that carries nothing, one past the deployment's ceiling, a
page token this gateway never issued, and a file whose bytes will not read back
or will not delete.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Collection
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any, cast
from unittest.mock import Mock

import pytest
from any_llm import LLMProvider
from sqlalchemy.exc import OperationalError, SQLAlchemyError

from gateway.api.deps import build_file_service
from gateway.core.config import GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.files_exceptions import (
    EmptyUploadError,
    FileNotServedError,
    FileStorageError,
    OwnerStorageFullError,
    ReservedPurposeError,
    UnknownPageCursorError,
    UploadTooLargeError,
    WorkspaceStorageFullError,
)
from gateway.models.files import FileObject
from gateway.ports.billing_port import BillingPort, FileAllowance
from gateway.ports.file_storage_port import FileStoragePort
from gateway.ports.provider_file_port import ProviderFilePort
from gateway.repositories.files import (
    FilePageQuery,
    FileProviderCopyRepository,
    FileRepositories,
    FileRepository,
)
from gateway.services.files import (
    FileBackends,
    FileDialect,
    FileListing,
    FileScope,
    FileService,
    NewFile,
    OwnerAllowance,
    OwnerAllowances,
)

_WORKSPACE = uuid.uuid4()
_DEFAULT_WORKSPACE = uuid.uuid4()


class _MemoryStore:
    def __init__(self, *, delete_error: Exception | None = None, read_error: Exception | None = None) -> None:
        self.blobs: dict[str, bytes] = {}
        self._delete_error = delete_error
        self._read_error = read_error

    async def allocate(self, file_id: str) -> str:
        return file_id

    async def put(self, storage_ref: str, data: bytes) -> None:
        self.blobs[storage_ref] = data

    async def get(self, storage_ref: str) -> bytes:
        return self.blobs[storage_ref]

    async def put_stream(self, storage_ref: str, chunks: AsyncIterator[bytes]) -> int:
        data = bytearray()
        async for chunk in chunks:
            data.extend(chunk)
        self.blobs[storage_ref] = bytes(data)
        return len(data)

    async def get_stream(self, storage_ref: str) -> Any:
        if self._read_error is not None:
            raise self._read_error
        yield self.blobs[storage_ref]

    async def delete(self, storage_ref: str) -> None:
        if self._delete_error is not None:
            raise self._delete_error
        self.blobs.pop(storage_ref, None)


class _FakeUnitOfWork:
    """Enough of a Unit of Work for the service: a block that opens and closes."""

    async def __aenter__(self) -> _FakeUnitOfWork:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None


class _StubFiles:
    """The file repository as the service uses it, answering from memory."""

    def __init__(
        self,
        *,
        add_error: Exception | None = None,
        delete_error: Exception | None = None,
        rows: list[FileObject] | None = None,
        reservation_gone: bool = False,
        usage: tuple[int, int] = (0, 0),
        owner_usage: tuple[int, int] = (0, 0),
    ) -> None:
        self._add_error = add_error
        self._usage = usage
        self.usage_reads: list[uuid.UUID] = []
        self._owner_usage = owner_usage
        self.owner_reads: list[tuple[str, tuple[uuid.UUID, ...]]] = []
        self._delete_error = delete_error
        self._rows = rows or []
        self._reservation_gone = reservation_gone
        self.added: list[FileObject] = []
        self.stored: list[FileObject] = []
        self.removed: list[str] = []
        self.discarded: list[str] = []

    async def workspace_usage(self, workspace_id: uuid.UUID, *, excluding_purpose: str) -> tuple[int, int]:
        assert excluding_purpose == "code_execution_output"
        self.usage_reads.append(workspace_id)
        return self._usage

    async def owner_usage(
        self, user_id: str, workspace_ids: Collection[uuid.UUID], *, excluding_purpose: str
    ) -> tuple[int, int]:
        assert excluding_purpose == "code_execution_output"
        self.owner_reads.append((user_id, tuple(workspace_ids)))
        return self._owner_usage

    async def add(self, record: FileObject) -> None:
        if self._add_error is not None:
            raise self._add_error
        self.added.append(record)

    async def mark_stored(self, record: FileObject, size: int) -> bool:
        if self._reservation_gone:
            return False
        record.bytes = size
        record.pending_since = None
        self.stored.append(record)
        return True

    async def remove_all(self, file_ids: Collection[str]) -> None:
        self.removed.extend(file_ids)

    async def page(self, query: FilePageQuery) -> list[FileObject]:
        return self._rows[: query.limit]

    async def any_owned(self, *args: object, **kwargs: object) -> FileObject | None:
        return self._rows[0] if self._rows else None

    async def live(self, file_id: str, *args: object, **kwargs: object) -> FileObject | None:
        return next((row for row in self._rows if row.id == file_id), None)

    async def soft_delete(self, record: FileObject, at: datetime) -> None:
        if self._delete_error is not None:
            raise self._delete_error
        self.discarded.append(record.id)


def _row(file_id: str = "file-1", *, storage_ref: str | None = "blob-1") -> FileObject:
    return FileObject(
        id=file_id,
        user_id="u1",
        workspace_id=_WORKSPACE,
        filename="report.csv",
        mime_type="text/csv",
        bytes=4,
        purpose="user_data",
        storage_ref=storage_ref,
        created_at=datetime.now(UTC),
    )


def _service(
    store: _MemoryStore,
    files: _StubFiles,
    *,
    workspace_error: BaseException | None = None,
    owner_allowances: OwnerAllowances | None = None,
    **config: Any,
) -> FileService:
    async def _default_workspace() -> uuid.UUID:
        if workspace_error is not None:
            raise workspace_error
        return _DEFAULT_WORKSPACE

    return FileService(
        cast(UnitOfWork, _FakeUnitOfWork()),
        FileRepositories(files=cast(FileRepository, files), provider_copies=cast(FileProviderCopyRepository, None)),
        FileBackends(storage=cast(FileStoragePort, store), provider_files=cast(ProviderFilePort, None)),
        GatewayConfig(**config),
        _default_workspace,
        owner_allowances,
    )


async def _chunks(*parts: bytes) -> AsyncIterator[bytes]:
    for part in parts:
        yield part


def _upload(*parts: bytes, workspace_id: uuid.UUID | None = _WORKSPACE) -> NewFile:
    return NewFile(
        user_id="u1",
        workspace_id=workspace_id,
        filename="report.csv",
        content_type="text/csv",
        purpose="user_data",
        chunks=_chunks(*parts),
    )


@pytest.mark.asyncio
async def test_an_upload_whose_row_will_not_land_writes_no_bytes() -> None:
    store = _MemoryStore()
    service = _service(store, _StubFiles(add_error=SQLAlchemyError()))

    with pytest.raises(FileStorageError):
        await service.store(_upload(b"a,b\n"))

    assert store.blobs == {}


@pytest.mark.asyncio
async def test_a_stored_upload_is_reserved_first_and_stamped_once_its_bytes_land() -> None:
    store = _MemoryStore()
    files = _StubFiles()

    record = await _service(store, files).store(_upload(b"a,b\n"))

    assert files.added == [record]
    assert files.stored == [record]
    assert record.pending_since is None
    assert record.bytes == len(b"a,b\n")
    assert store.blobs == {record.storage_ref: b"a,b\n"}


@pytest.mark.asyncio
async def test_an_empty_upload_is_refused_and_gives_its_reservation_back() -> None:
    store = _MemoryStore()
    files = _StubFiles()

    with pytest.raises(EmptyUploadError):
        await _service(store, files).store(_upload())

    assert files.stored == []
    assert files.removed == [files.added[0].id]
    assert store.blobs == {}


@pytest.mark.asyncio
async def test_an_upload_past_the_ceiling_is_refused_and_gives_its_reservation_back() -> None:
    store = _MemoryStore()
    files = _StubFiles()

    with pytest.raises(UploadTooLargeError):
        await _service(store, files, files_max_bytes=4).store(_upload(b"12345"))

    assert files.removed == [files.added[0].id]
    assert store.blobs == {}


@pytest.mark.asyncio
async def test_no_workspace_allowance_reads_no_usage() -> None:
    files = _StubFiles()

    await _service(_MemoryStore(), files, files_workspace_max_bytes=None, files_workspace_max_files=None).store(
        _upload(b"a,b\n")
    )

    assert files.usage_reads == []


@pytest.mark.asyncio
async def test_an_upload_within_the_workspace_allowance_is_stored() -> None:
    store = _MemoryStore()
    files = _StubFiles(usage=(1, 4))

    record = await _service(store, files, files_workspace_max_bytes=8, files_workspace_max_files=2).store(
        _upload(b"a,b\n")
    )

    assert files.usage_reads == [_WORKSPACE]
    assert store.blobs == {record.storage_ref: b"a,b\n"}


@pytest.mark.asyncio
async def test_the_default_allowance_is_one_gigabyte_and_five_hundred_files() -> None:
    config = GatewayConfig()

    assert config.files_workspace_max_bytes == 1024**3
    assert config.files_workspace_max_files == 500


@pytest.mark.asyncio
async def test_an_upload_claiming_the_code_execution_output_purpose_is_refused() -> None:
    store = _MemoryStore()
    files = _StubFiles()

    with pytest.raises(ReservedPurposeError):
        await _service(store, files).store(replace(_upload(b"a,b\n"), purpose="code_execution_output"))

    assert files.added == []
    assert store.blobs == {}


@pytest.mark.asyncio
async def test_a_workspace_at_its_file_count_refuses_an_upload_before_reserving_it() -> None:
    store = _MemoryStore()
    files = _StubFiles(usage=(2, 4))

    with pytest.raises(WorkspaceStorageFullError):
        await _service(store, files, files_workspace_max_files=2).store(_upload(b"a,b\n"))

    assert files.added == []
    assert store.blobs == {}


@pytest.mark.asyncio
async def test_an_upload_past_the_workspace_bytes_is_refused_and_keeps_nothing() -> None:
    store = _MemoryStore()
    files = _StubFiles(usage=(1, 6))

    with pytest.raises(WorkspaceStorageFullError):
        await _service(store, files, files_workspace_max_bytes=8).store(_upload(b"a,b\n"))

    assert files.removed == [files.added[0].id]
    assert store.blobs == {}


@pytest.mark.asyncio
async def test_a_master_key_upload_is_checked_against_the_default_workspace() -> None:
    files = _StubFiles()

    await _service(_MemoryStore(), files).store(_upload(b"a,b\n", workspace_id=None))

    assert files.usage_reads == [_DEFAULT_WORKSPACE]


_MEMBER = uuid.uuid4()
_ORGANIZATION = uuid.uuid4()
_SIBLING_WORKSPACE = uuid.uuid4()


class _PlanBilling:
    """The billing port's file allowance alone, granting ``allowance`` to ``_MEMBER``."""

    def __init__(self, allowance: FileAllowance | None, *, error: Exception | None = None) -> None:
        self._allowance = allowance
        self._error = error

    async def file_allowance(self, *, organization_id: uuid.UUID, actor_user_id: uuid.UUID) -> FileAllowance | None:
        if self._error is not None:
            raise self._error
        assert organization_id == _ORGANIZATION
        return self._allowance if actor_user_id == _MEMBER else None


def _allowances(allowance: FileAllowance | None, *, error: Exception | None = None) -> OwnerAllowances:
    async def organization_for(workspace_id: uuid.UUID) -> uuid.UUID | None:
        return _ORGANIZATION

    async def workspaces_in(organization_id: uuid.UUID) -> list[uuid.UUID]:
        return [_WORKSPACE, _SIBLING_WORKSPACE]

    return OwnerAllowances(cast(BillingPort, _PlanBilling(allowance, error=error)), organization_for, workspaces_in)


def _member_upload(*parts: bytes) -> NewFile:
    return replace(_upload(*parts), user_id=str(_MEMBER))


@pytest.mark.asyncio
async def test_a_plan_holder_is_held_to_their_plan_across_the_organization_instead_of_the_workspace() -> None:
    store = _MemoryStore()
    files = _StubFiles(usage=(2, 8), owner_usage=(1, 4))
    service = _service(
        store,
        files,
        owner_allowances=_allowances(FileAllowance(max_bytes=8, max_file_bytes=8, max_files=2)),
        files_workspace_max_bytes=8,
        files_workspace_max_files=2,
    )

    record = await service.store(_member_upload(b"a,b\n"))

    assert files.usage_reads == []
    assert files.owner_reads == [(str(_MEMBER), (_WORKSPACE, _SIBLING_WORKSPACE))]
    assert store.blobs == {record.storage_ref: b"a,b\n"}
    assert record.owner_allowance is True


@pytest.mark.asyncio
async def test_a_plan_holder_past_their_plan_is_refused_with_the_plan_named() -> None:
    files = _StubFiles(owner_usage=(1, 6))
    service = _service(
        _MemoryStore(), files, owner_allowances=_allowances(FileAllowance(max_bytes=8, max_file_bytes=8))
    )

    with pytest.raises(OwnerStorageFullError, match="plan"):
        await service.store(_member_upload(b"a,b\n"))


@pytest.mark.asyncio
async def test_a_plan_holds_one_file_to_its_own_size() -> None:
    service = _service(
        _MemoryStore(), _StubFiles(), owner_allowances=_allowances(FileAllowance(max_bytes=100, max_file_bytes=3))
    )

    with pytest.raises(UploadTooLargeError):
        await service.store(_member_upload(b"a,b\n"))


@pytest.mark.asyncio
async def test_a_plan_file_may_be_larger_than_the_workspace_per_file_limit() -> None:
    service = _service(
        _MemoryStore(),
        _StubFiles(),
        owner_allowances=_allowances(FileAllowance(max_bytes=100, max_file_bytes=8)),
        files_workspace_max_file_bytes=2,
    )

    record = await service.store(_member_upload(b"a,b\n"))

    assert record.bytes == 4


@pytest.mark.asyncio
async def test_an_upload_without_a_plan_is_held_to_the_workspace_per_file_limit() -> None:
    service = _service(_MemoryStore(), _StubFiles(), files_workspace_max_file_bytes=3)

    with pytest.raises(UploadTooLargeError):
        await service.store(_upload(b"a,b\n"))


@pytest.mark.asyncio
async def test_a_plan_file_stays_under_the_deployment_per_file_limit() -> None:
    service = _service(
        _MemoryStore(),
        _StubFiles(),
        owner_allowances=_allowances(FileAllowance(max_bytes=100, max_file_bytes=100)),
        files_max_bytes=3,
    )

    with pytest.raises(UploadTooLargeError):
        await service.store(_member_upload(b"a,b\n"))


@pytest.mark.asyncio
async def test_a_member_without_a_plan_stays_on_the_workspace_limits() -> None:
    files = _StubFiles(usage=(2, 4))
    service = _service(
        _MemoryStore(),
        files,
        owner_allowances=_allowances(FileAllowance(max_bytes=100, max_file_bytes=100)),
        files_workspace_max_files=2,
    )

    with pytest.raises(WorkspaceStorageFullError) as refused:
        await service.store(_upload(b"a,b\n"))

    assert not isinstance(refused.value, OwnerStorageFullError)
    assert files.owner_reads == []


@pytest.mark.asyncio
async def test_a_billing_port_that_fails_leaves_the_member_on_the_workspace_limits() -> None:
    files = _StubFiles()
    service = _service(_MemoryStore(), files, owner_allowances=_allowances(None, error=RuntimeError("down")))

    record = await service.store(_member_upload(b"a,b\n"))

    assert files.usage_reads == [_WORKSPACE]
    assert files.owner_reads == []
    assert record.owner_allowance is False


@pytest.mark.asyncio
async def test_a_billing_port_database_error_fails_the_upload_closed() -> None:
    """The port reads on the request's session, which the error leaves unusable for any usage read."""
    store = _MemoryStore()
    files = _StubFiles()
    service = _service(
        store, files, owner_allowances=_allowances(None, error=OperationalError("SELECT", {}, Exception()))
    )

    with pytest.raises(FileStorageError):
        await service.store(_member_upload(b"a,b\n"))

    assert files.usage_reads == []
    assert files.added == []
    assert store.blobs == {}


@pytest.mark.asyncio
async def test_an_allowance_carries_the_organizations_workspaces() -> None:
    allowance = await _allowances(FileAllowance(max_bytes=8, max_file_bytes=4, max_files=3)).for_owner(
        _WORKSPACE, str(_MEMBER)
    )

    assert allowance == OwnerAllowance(
        max_bytes=8, max_file_bytes=4, max_files=3, workspace_ids=(_WORKSPACE, _SIBLING_WORKSPACE)
    )


@pytest.mark.asyncio
async def test_a_user_id_that_names_no_member_holds_no_allowance() -> None:
    allowances = _allowances(FileAllowance(max_bytes=8, max_file_bytes=4))

    assert await allowances.for_owner(_WORKSPACE, "service-user") is None


@pytest.mark.asyncio
async def test_an_upload_reclaimed_while_it_was_writing_is_refused_and_takes_its_bytes() -> None:
    """The sweep can reach a reservation mid-write, and a silent stamp would claim a file nobody holds."""
    store = _MemoryStore()
    files = _StubFiles(reservation_gone=True)

    with pytest.raises(FileStorageError):
        await _service(store, files).store(_upload(b"a,b\n"))

    assert store.blobs == {}


@pytest.mark.asyncio
async def test_a_master_key_upload_lands_in_the_default_workspace() -> None:
    files = _StubFiles()

    record = await _service(_MemoryStore(), files).store(_upload(b"a,b\n", workspace_id=None))

    assert record.workspace_id == _DEFAULT_WORKSPACE
    assert files.added == [record]


@pytest.mark.asyncio
@pytest.mark.parametrize("workspace_id", [None, _WORKSPACE])
async def test_output_builder_requires_explicit_workspace_for_uploads(
    monkeypatch: pytest.MonkeyPatch, workspace_id: uuid.UUID | None
) -> None:
    store = _MemoryStore()
    files = _StubFiles()
    repositories = FileRepositories(
        files=cast(FileRepository, files), provider_copies=cast(FileProviderCopyRepository, None)
    )
    monkeypatch.setattr(FileRepositories, "on", Mock(return_value=repositories))
    backends = FileBackends(storage=cast(FileStoragePort, store), provider_files=cast(ProviderFilePort, None))
    service = build_file_service(cast(UnitOfWork, _FakeUnitOfWork()), backends, GatewayConfig())

    if workspace_id is None:
        with pytest.raises(
            RuntimeError, match="Unscoped uploads are not supported in this context; specify a workspace"
        ):
            await service.store(_upload(b"payload", workspace_id=None))
        assert files.added == []
        assert store.blobs == {}
    else:
        record = await service.store(_upload(b"payload", workspace_id=workspace_id))
        assert record.workspace_id == workspace_id
        assert files.added == [record]
        assert store.blobs == {record.id: b"payload"}


@pytest.mark.asyncio
async def test_a_page_token_this_gateway_did_not_issue_is_refused() -> None:
    listing = FileListing(
        scope=FileScope(user_id="u1", workspace_id=_WORKSPACE),
        dialect=FileDialect.ANTHROPIC,
        limit=10,
        cursor="not-a-token",
    )

    with pytest.raises(UnknownPageCursorError):
        await _service(_MemoryStore(), _StubFiles()).page(listing)


@pytest.mark.asyncio
@pytest.mark.parametrize("delete_error", [OSError("read-only store"), ValueError("ref escapes the store")])
async def test_a_cleanup_that_fails_does_not_replace_the_refusal_it_follows(delete_error: Exception) -> None:
    """An orphaned blob is a smaller failure than losing why the upload was refused."""
    store = _MemoryStore(delete_error=delete_error)

    with pytest.raises(EmptyUploadError):
        await _service(store, _StubFiles()).store(_upload())

    with pytest.raises(FileStorageError):
        await _service(store, _StubFiles(add_error=SQLAlchemyError())).store(_upload(b"a,b\n"))


@pytest.mark.asyncio
async def test_a_file_whose_row_will_not_change_is_still_served() -> None:
    files = _StubFiles(delete_error=SQLAlchemyError(), rows=[_row()])
    store = _MemoryStore()
    store.blobs["blob-1"] = b"a,b\n"

    with pytest.raises(FileStorageError):
        await _service(store, files).discard("file-1", FileScope(user_id="u1", workspace_id=_WORKSPACE))

    # The bytes stay, because the caller is still served the file.
    assert store.blobs == {"blob-1": b"a,b\n"}


@pytest.mark.asyncio
@pytest.mark.parametrize("delete_error", [OSError("read-only store"), ValueError("ref escapes the store")])
async def test_a_blob_that_will_not_delete_does_not_undo_a_completed_discard(delete_error: Exception) -> None:
    files = _StubFiles(rows=[_row()])

    await _service(_MemoryStore(delete_error=delete_error), files).discard(
        "file-1", FileScope(user_id="u1", workspace_id=_WORKSPACE)
    )

    assert files.discarded == ["file-1"]


@pytest.mark.asyncio
async def test_a_row_holding_no_bytes_is_not_served() -> None:
    files = _StubFiles(rows=[_row(storage_ref=None)])

    with pytest.raises(FileNotServedError):
        await _service(_MemoryStore(), files).content("file-1", FileScope(user_id="u1", workspace_id=_WORKSPACE))


@pytest.mark.asyncio
@pytest.mark.parametrize("read_error", [OSError("blob missing"), ValueError("ref escapes the store")])
async def test_bytes_that_will_not_read_back_are_a_storage_failure(read_error: Exception) -> None:
    files = _StubFiles(rows=[_row()])
    store = _MemoryStore(read_error=read_error)

    with pytest.raises(FileStorageError):
        await _service(store, files).content("file-1", FileScope(user_id="u1", workspace_id=_WORKSPACE))


@pytest.mark.asyncio
async def test_staged_upload_probe_reads_one_chunk_and_closes(monkeypatch: pytest.MonkeyPatch) -> None:
    store = _MemoryStore()
    closed = False

    async def get_stream(storage_ref: str) -> AsyncGenerator[bytes, None]:
        nonlocal closed
        assert storage_ref == "blob-1"
        try:
            yield b"first chunk"
            pytest.fail("The probe read past the first chunk")
        finally:
            closed = True

    monkeypatch.setattr(store, "get_stream", get_stream)
    service = _service(store, _StubFiles(rows=[_row()]))
    staged = await service.staged_upload("file-1", FileScope(user_id="u1", workspace_id=_WORKSPACE))
    assert staged is not None
    await service.probe_staged_upload(staged)
    assert closed


@pytest.mark.asyncio
async def test_an_upload_whose_workspace_will_not_resolve_takes_its_blob_with_it() -> None:
    """The workspace is resolved after the bytes are written, so its failure owns them too."""
    store = _MemoryStore()
    service = _service(store, _StubFiles(), workspace_error=RuntimeError("no default workspace"))

    with pytest.raises(RuntimeError, match="no default workspace"):
        await service.store(_upload(b"a,b\n", workspace_id=None))

    assert store.blobs == {}


@pytest.mark.asyncio
async def test_an_upload_cancelled_before_its_commit_takes_its_blob_with_it() -> None:
    """Cancellation inside the block is knowably pre-commit, so no row can be stranded."""
    store = _MemoryStore()
    service = _service(store, _StubFiles(), workspace_error=asyncio.CancelledError())

    with pytest.raises(asyncio.CancelledError):
        await service.store(_upload(b"a,b\n", workspace_id=None))

    assert store.blobs == {}


def test_the_service_answers_which_providers_hold_a_copy_of_an_attachment() -> None:
    """The copy table reached through the service, so a caller learns it before asking for copies."""
    service = _service(_MemoryStore(), _StubFiles())

    assert service.provider_holds_copies(LLMProvider.ANTHROPIC)
    assert service.provider_holds_copies(LLMProvider.OPENAI)
    assert not service.provider_holds_copies(LLMProvider.GEMINI)


def test_the_service_answers_which_providers_take_an_attachment_upload() -> None:
    """The upload table reached through the service, so a caller learns it before asking for a URI."""
    service = _service(_MemoryStore(), _StubFiles())

    assert service.uploads_attachments(LLMProvider.GEMINI)
    assert not service.uploads_attachments(LLMProvider.VERTEXAI)
    assert not service.uploads_attachments(None)
