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
from sqlalchemy.exc import SQLAlchemyError

from gateway.api.deps import build_file_service
from gateway.core.config import GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.files_exceptions import (
    EmptyUploadError,
    FileNotServedError,
    FilePathTakenError,
    FileStorageError,
    ReservedPurposeError,
    UnknownPageCursorError,
    UploadTooLargeError,
    WorkspaceStorageFullError,
)
from gateway.models.files import FileObject
from gateway.ports.file_storage_port import FileStoragePort
from gateway.ports.provider_file_port import ProviderFilePort
from gateway.repositories.files import (
    FilePageQuery,
    FileProviderCopyRepository,
    FileRepositories,
    FileRepository,
)
from gateway.services.files import FileBackends, FileDialect, FileListing, FileScope, FileService, NewFile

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
        collisions: int = 0,
    ) -> None:
        # How many stamps or moves to refuse as another write landing at the same path.
        self._collisions = collisions
        self.reloads = 0
        self._add_error = add_error
        self._usage = usage
        self.usage_reads: list[uuid.UUID] = []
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

    async def live_at_path(self, path: str, owner: str | None, workspace_id: uuid.UUID) -> FileObject | None:
        return next((row for row in self._rows if row.path == path and row.user_id == owner), None)

    async def add(self, record: FileObject) -> None:
        if self._add_error is not None:
            raise self._add_error
        self.added.append(record)

    def _served_at(self, path: str | None, owner: str | None, but: str) -> list[FileObject]:
        return [row for row in self._rows if row.path == path and row.user_id == owner and row.id != but]

    def _collide(self) -> None:
        if self._collisions:
            self._collisions -= 1
            raise FilePathTakenError

    async def retire_path(self, record: FileObject, at: datetime) -> list[str]:
        return [row.storage_ref for row in self._served_at(record.path, record.user_id, record.id) if row.storage_ref]

    async def mark_stored(self, record: FileObject, size: int, *, metadata: dict[str, Any] | None = None) -> bool:
        self._collide()
        if self._reservation_gone:
            return False
        record.bytes = size
        record.pending_since = None
        if metadata is not None:
            record.metadata_ = metadata
        self.stored.append(record)
        return True

    async def reload(self, record: FileObject) -> None:
        self.reloads += 1

    async def move_path(self, record: FileObject, path: str, filename: str, at: datetime) -> list[str]:
        self._collide()
        retired = [row.storage_ref for row in self._served_at(path, record.user_id, record.id) if row.storage_ref]
        record.path, record.filename = path, filename
        return retired

    async def retire_tree(
        self, owner: str | None, workspace_id: uuid.UUID, *, prefix: str, at: datetime
    ) -> list[str | None]:
        return [row.storage_ref for row in self._rows if row.user_id == owner and (row.path or "").startswith(prefix)]

    async def tree(
        self, owner: str | None, workspace_id: uuid.UUID, *, prefix: str, limit: int, after: str | None = None
    ) -> list[FileObject]:
        rows = sorted(
            (r for r in self._rows if r.user_id == owner and r.path and r.path.startswith(prefix)),
            key=lambda r: r.path or "",
        )
        return [r for r in rows if after is None or (r.path or "") > after][:limit]

    async def files_named(
        self, owner: str | None, workspace_id: uuid.UUID, *, prefix: str, name: str, limit: int
    ) -> list[FileObject]:
        rows = await self.tree(owner, workspace_id, prefix=prefix, limit=limit)
        return [r for r in rows if (r.path or "").endswith(f"/{name}")]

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


def _row(
    file_id: str = "file-1", *, storage_ref: str | None = "blob-1", path: str | None = None, mime_type: str = "text/csv"
) -> FileObject:
    return FileObject(
        id=file_id,
        user_id="u1",
        workspace_id=_WORKSPACE,
        filename="report.csv",
        path=path,
        mime_type=mime_type,
        bytes=4,
        purpose="user_data",
        storage_ref=storage_ref,
        created_at=datetime.now(UTC),
        metadata_={},
    )


def _service(
    store: _MemoryStore, files: _StubFiles, *, workspace_error: BaseException | None = None, **config: Any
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
async def test_retention_expires_an_upload_but_not_a_file_at_a_path() -> None:
    service = _service(_MemoryStore(), _StubFiles(), files_retention_hours=1)

    upload = await service.store(_upload(b"a,b\n"))
    at_path = await service.store(replace(_upload(b"a,b\n"), path="skills/demo/SKILL.md"))

    assert upload.expires_at is not None
    assert at_path.expires_at is None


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
async def test_a_full_workspace_can_still_rewrite_a_file_at_its_path() -> None:
    store = _MemoryStore()
    current = _row()
    current.path = "AGENTS.md"
    files = _StubFiles(rows=[current], usage=(2, 8))

    record = await _service(store, files, files_workspace_max_bytes=8, files_workspace_max_files=2).store(
        replace(_upload(b"a,b\n"), path="AGENTS.md")
    )

    assert store.blobs == {record.storage_ref: b"a,b\n"}


@pytest.mark.asyncio
async def test_a_master_key_upload_is_checked_against_the_default_workspace() -> None:
    files = _StubFiles()

    await _service(_MemoryStore(), files).store(_upload(b"a,b\n", workspace_id=None))

    assert files.usage_reads == [_DEFAULT_WORKSPACE]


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


# -- Otari Files: paths ---------------------------------------------------------

_SCOPE = FileScope(user_id="u1", workspace_id=_WORKSPACE)


def _at(path: str, *parts: bytes) -> NewFile:
    return replace(_upload(*parts), path=path, filename=None, content_type=None)


@pytest.mark.asyncio
async def test_a_rewrite_removes_the_bytes_of_the_version_it_replaces() -> None:
    """A retired version drops out of the workspace's usage, so leaving its bytes would let rewrites grow disk."""
    store = _MemoryStore()
    store.blobs["old-blob"] = b"v1"
    files = _StubFiles(rows=[_row("old", storage_ref="old-blob", path="AGENTS.md")])

    record = await _service(store, files).store(_at("AGENTS.md", b"v2"))

    assert store.blobs == {record.storage_ref: b"v2"}


@pytest.mark.asyncio
@pytest.mark.parametrize("delete_error", [OSError("read-only store"), ValueError("ref escapes the store")])
async def test_a_retired_blob_that_will_not_delete_leaves_the_rewrite_served(delete_error: Exception) -> None:
    """The row is already retired, so the sweep takes the bytes later."""
    store = _MemoryStore(delete_error=delete_error)
    store.blobs["old-blob"] = b"v1"
    files = _StubFiles(rows=[_row("old", storage_ref="old-blob", path="AGENTS.md")])

    record = await _service(store, files).store(_at("AGENTS.md", b"v2"))

    assert files.stored == [record]
    assert store.blobs["old-blob"] == b"v1"


@pytest.mark.asyncio
async def test_deleting_a_file_or_a_folder_by_path_removes_their_bytes() -> None:
    store = _MemoryStore()
    rows = [_row("a", storage_ref="a-blob", path="notes/a.md"), _row("b", storage_ref="b-blob", path="notes/b.md")]
    rows.append(_row("c", storage_ref="c-blob", path="AGENTS.md"))
    store.blobs.update({"a-blob": b"a", "b-blob": b"b", "c-blob": b"c"})
    service = _service(store, _StubFiles(rows=rows))

    assert await service.discard_at("AGENTS.md", _SCOPE) == "AGENTS.md"
    assert await service.discard_folder("notes", _SCOPE) == ("notes", 2)

    assert store.blobs == {}


@pytest.mark.asyncio
async def test_a_move_removes_the_bytes_of_what_it_replaces() -> None:
    store = _MemoryStore()
    store.blobs.update({"a-blob": b"a", "b-blob": b"b"})
    rows = [_row("a", storage_ref="a-blob", path="a.md"), _row("b", storage_ref="b-blob", path="b.md")]

    moved = await _service(store, _StubFiles(rows=rows)).move("a.md", "b.md", _SCOPE)

    assert moved.path == "b.md"
    assert store.blobs == {"a-blob": b"a"}


@pytest.mark.asyncio
async def test_a_write_that_collides_at_its_path_lands_on_its_second_try() -> None:
    """Two writers to one path: the one that commits second retires the first and wins."""
    store = _MemoryStore()
    files = _StubFiles(collisions=1)

    record = await _service(store, files).store(_at("AGENTS.md", b"mine"))

    assert files.stored == [record]
    assert files.reloads == 1
    assert store.blobs == {record.storage_ref: b"mine"}


@pytest.mark.asyncio
async def test_a_write_that_keeps_colliding_is_a_conflict_and_takes_its_bytes() -> None:
    store = _MemoryStore()
    files = _StubFiles(collisions=2)

    with pytest.raises(FilePathTakenError):
        await _service(store, files).store(_at("AGENTS.md", b"mine"))

    assert files.stored == []
    assert files.removed == [files.added[0].id]
    assert store.blobs == {}


@pytest.mark.asyncio
async def test_a_move_that_collides_is_tried_once_more_and_then_is_a_conflict() -> None:
    rows = [_row("a", storage_ref="a-blob", path="a.md")]

    moved = await _service(_MemoryStore(), _StubFiles(rows=rows, collisions=1)).move("a.md", "b.md", _SCOPE)
    assert moved.path == "b.md"

    with pytest.raises(FilePathTakenError):
        await _service(_MemoryStore(), _StubFiles(rows=rows, collisions=2)).move("b.md", "c.md", _SCOPE)


@pytest.mark.asyncio
async def test_writing_a_skill_records_its_description_so_listing_reads_no_blob() -> None:
    files = _StubFiles()
    store = _MemoryStore()
    service = _service(store, files)
    skill = b"---\nname: Pirate\ndescription: Talk like a pirate.\n---\nArr.\n"

    record = await service.store(_at("skills/pirate-review/SKILL.md", skill))
    await service.store(_at("skills/pirate-review/notes.md", b"- arr"))
    assert record.metadata_ == {"skill": {"description": "Talk like a pirate."}}

    files._rows = [*files.stored]
    store.blobs.clear()
    summaries = await service.skills(_SCOPE)

    assert [(s.name, s.description) for s in summaries] == [("pirate-review", "Talk like a pirate.")]


@pytest.mark.asyncio
async def test_a_skill_written_before_its_row_recorded_anything_is_read() -> None:
    store = _MemoryStore()
    store.blobs["old"] = b"---\ndescription: From the blob.\n---\n"
    row = _row("s", storage_ref="old", path="skills/legacy/SKILL.md", mime_type="text/markdown")

    summaries = await _service(store, _StubFiles(rows=[row])).skills(_SCOPE)

    assert [(s.name, s.description) for s in summaries] == [("legacy", "From the blob.")]


@pytest.mark.asyncio
async def test_a_tree_page_says_where_the_next_one_starts() -> None:
    rows = [_row(name, path=f"{name}.md") for name in ("a", "b", "c")]
    service = _service(_MemoryStore(), _StubFiles(rows=rows))

    first = await service.tree(_SCOPE, limit=2)
    assert ([r.path for r in first.files], first.next_cursor) == (["a.md", "b.md"], "b.md")
    rest = await service.tree(_SCOPE, limit=2, cursor=first.next_cursor)
    assert ([r.path for r in rest.files], rest.next_cursor) == (["c.md"], None)
