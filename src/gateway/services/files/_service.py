from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Collection, Sequence
from contextlib import aclosing
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any, ClassVar

from any_llm import LLMProvider

from gateway.core.config import GatewayConfig
from gateway.core.database import DATABASE_ERRORS, describe_database_error
from gateway.core.media_types import guess_mime_type, may_be_text
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.files_exceptions import (
    AttachedFileUnavailableError,
    EmptyUploadError,
    FileNotServedError,
    FileOwnerNotFoundError,
    FilePathNeedsWorkspaceError,
    FilePathTakenError,
    FileStorageError,
    ProviderUploadDisabledError,
    ReservedPurposeError,
    UnknownPageCursorError,
    UploadTooLargeError,
    WorkspaceStorageFullError,
)
from gateway.log_config import logger
from gateway.models.files import FileObject, new_file_id
from gateway.ports.file_storage_port import FILE_STORE_ERRORS, FileStoragePort
from gateway.ports.provider_file_port import ProviderFilePort
from gateway.repositories.files import FilePageQuery, FileRepositories
from gateway.services.files._attachment_uploads import upload_attachment, uploads_attachments
from gateway.services.files._file_ids import file_id_in, page_token
from gateway.services.files._metadata import expiry_for
from gateway.services.files._paths import (
    MAX_SKILL_BYTES,
    SKILL_FILE,
    SKILLS_ROOT,
    SkillSummary,
    normalize_path,
    normalize_prefix,
    recorded_description,
    skill_metadata,
    skill_name_of,
    summarize_skill,
)
from gateway.services.files._provider_uploads import ProviderCopies
from gateway.services.files._removal_listener import FileRemovalListener
from gateway.services.files._staging import CODE_EXECUTION_OUTPUT_PURPOSE, StagedFile
from gateway.types.provider_account import ProviderAccount, ResolvedCredential

DefaultWorkspace = Callable[[], Awaitable[uuid.UUID]]

# It has to outlast the slowest accepted write, because a row younger than this may still be
# receiving its bytes.
_PENDING_GRACE = timedelta(hours=1)
_OUTPUT_AVAILABILITY_TIMEOUT_SECONDS = 1.0


# The most files one tree listing returns, and the most skills one tree lists.
_MAX_TREE = 1000


class FileDialect(StrEnum):
    """Both dialects share paths and verbs and one set of rows; they differ in how a page is
    resumed, so a listing gets its own cursor back.
    """

    OPENAI = "openai"
    ANTHROPIC = "anthropic"


@dataclass(frozen=True)
class FileScope:
    """``workspace_id`` is None for the master key, which acts deployment-wide and sees every
    workspace. ``shared`` turns a path operation to the workspace's shared tree, which has no
    owner; nothing addressed by ID reaches a shared file.
    """

    user_id: str
    workspace_id: uuid.UUID | None = None
    shared: bool = False

    @property
    def owner(self) -> str | None:
        """Whose tree a path names: the caller's, or None for the workspace's shared tree."""
        return None if self.shared else self.user_id


@dataclass(frozen=True)
class NewFile:
    # None for a file written to its workspace's shared tree, which needs a path.
    user_id: str | None
    # None for a master-key upload, which lands in the deployment's default workspace.
    workspace_id: uuid.UUID | None
    filename: str | None
    content_type: str | None
    purpose: str
    chunks: AsyncIterator[bytes]
    # Where the file sits in its owner's tree, already normalized. A file
    # written at a path replaces whatever was served there.
    path: str | None = None


@dataclass(frozen=True)
class NewOutput:
    file_id: str
    user_id: str
    workspace_id: uuid.UUID
    filename: str
    mime_type: str
    purpose: str
    expires_at: datetime | None
    provider: str | None = None
    provider_instance: str | None = None
    provider_container_id: str | None = None


@dataclass(frozen=True)
class FileListing:
    # The default is OpenAI's; the ceiling is well under OpenAI's 10000 because a page is one query
    # and one JSON body.
    DEFAULT_LIMIT: ClassVar[int] = 100
    MAX_LIMIT: ClassVar[int] = 1000

    scope: FileScope
    dialect: FileDialect
    limit: int = DEFAULT_LIMIT
    ascending: bool = False
    purpose: str | None = None
    file_ids: Sequence[str] | None = None
    cursor: str | None = None


@dataclass(frozen=True)
class FilePage:
    files: list[FileObject]
    next_cursor: str | None


@dataclass(frozen=True)
class FileContent:
    chunks: AsyncGenerator[bytes, None]
    filename: str
    mime_type: str


@dataclass(frozen=True)
class FileTreePage:
    """One page of a tree listing, in path order."""

    files: list[FileObject]
    # The path a following request resumes after, or None when this page is the last.
    next_cursor: str | None


@dataclass(frozen=True)
class SkillDocument:
    """A skill as an agent loads it: its ``SKILL.md`` text and the other files beside it."""

    instructions: str
    files: list[str]
    # Whether the skill holds more files than ``files`` lists.
    more_files: bool = False


@dataclass(frozen=True)
class FileBackends:
    storage: FileStoragePort
    provider_files: ProviderFilePort


@dataclass(frozen=True)
class SweepBatch:
    reclaimed: int
    # Rows inspected, including failed deletions; a short batch ends this scan.
    seen: int
    # Last inspected (created_at, id); advances past failed deletions so they do not block later
    # candidates in the same tick.
    cursor: tuple[datetime, str] | None


class FileService:
    """The row is written first, so whatever stops an upload partway leaves a row naming its blob
    for the sweep, never orphaned bytes.
    """

    def __init__(
        self,
        uow: UnitOfWork,
        repositories: FileRepositories,
        backends: FileBackends,
        config: GatewayConfig,
        default_workspace: DefaultWorkspace,
        removal_listener: FileRemovalListener,
    ) -> None:
        self._uow = uow
        self._removal_listener = removal_listener
        self._files = repositories.files
        self._copies = repositories.provider_copies
        self._file_store = backends.storage
        self._provider_files = backends.provider_files
        self._config = config
        self._default_workspace = default_workspace
        self._provider_copies = ProviderCopies(uow, repositories.provider_copies, backends, config)

    async def lock_owned(self, user_ids: Collection[str]) -> list[str]:
        """Lock the files these users own, deleted ones included, and return their ids.

        A delete or the sweep locks a file before the vector stores holding it, so a caller that goes on to lock
        those stores takes the files first too.
        """
        return await self._files.lock_owned(user_ids)

    async def release_owned(self, user_ids: Collection[str], to_user_id: str) -> None:
        """Their rows outlive the users, so the sweep still finds the bytes once the users are gone."""
        async with self._uow:
            released = await self._files.release_owned(user_ids, to_user_id, datetime.now(UTC))
            await self._removal_listener.files_gone(released)

    async def store(self, upload: NewFile) -> FileObject:
        # The workspace allowance leaves code-execution outputs out, so an upload claiming their
        # purpose would be stored uncounted.
        if upload.purpose == CODE_EXECUTION_OUTPUT_PURPOSE:
            raise ReservedPurposeError(upload.purpose)
        if upload.path is None and upload.user_id is None:
            msg = "A shared file needs a path"
            raise ValueError(msg)
        if upload.path is not None:
            if upload.workspace_id is None:
                raise FilePathNeedsWorkspaceError
            path = normalize_path(upload.path)
            upload = replace(upload, path=path, filename=upload.filename or path.rsplit("/", 1)[-1])
        upload, allowance = await self._allowance(upload)
        chunks = _capped(upload.chunks, self._config.files_max_bytes)
        if allowance is not None:
            chunks = _within_allowance(chunks, allowance)
        skill_text = None
        if upload.path is not None and skill_name_of(upload.path) is not None:
            # A skill's front matter is recorded on its row as it is written,
            # so listing skills reads no blob.
            skill_text = _Captured(MAX_SKILL_BYTES)
            chunks = skill_text.tee(chunks)
        file_id = new_file_id()
        storage_ref = await self._file_store.allocate(file_id)
        record = await self._reserve(upload, file_id, storage_ref)
        if await self._write(record, chunks, skill_text=skill_text) == 0:
            raise EmptyUploadError
        logger.info(
            "Stored file %s (%d bytes) for user %s in workspace %s",
            file_id,
            record.bytes,
            upload.user_id,
            record.workspace_id,
        )
        return record

    async def page(self, listing: FileListing) -> FilePage:
        limit = min(listing.limit, FileListing.MAX_LIMIT)
        anthropic = listing.dialect is FileDialect.ANTHROPIC
        cursor_id = listing.cursor
        if anthropic and cursor_id is not None:
            cursor_id = file_id_in(cursor_id)
            if cursor_id is None:
                raise UnknownPageCursorError
        query = FilePageQuery(
            user_id=listing.scope.user_id,
            workspace_id=listing.scope.workspace_id,
            purpose=listing.purpose,
            file_ids=listing.file_ids,
            ascending=listing.ascending,
            limit=limit + 1,
        )
        async with self._uow:
            if cursor_id is not None:
                query = replace(query, after=await self._position(cursor_id, listing))
            records = await self._files.page(query)

        has_more = len(records) > limit
        files = records[:limit]
        if not has_more:
            return FilePage(files=files, next_cursor=None)
        last = files[-1].id
        return FilePage(files=files, next_cursor=page_token(last) if anthropic else last)

    async def stored_file(self, file_id: str, scope: FileScope) -> FileObject:
        async with self._uow:
            record = await self._files.live(file_id, scope.user_id, workspace_id=scope.workspace_id)
        if record is None:
            raise FileNotServedError
        return record

    async def content(self, file_id: str, scope: FileScope) -> FileContent:
        """The first chunk is read here so a gone or unreadable blob fails now, while the failure
        can still be reported.
        """
        return await self.open(await self.stored_file(file_id, scope))

    async def open(self, record: FileObject) -> FileContent:
        """Open the bytes of a file the caller has already been proved to reach, such as one :meth:`at_path` found.

        Raises:
            FileNotServedError: the row holds no bytes.
            FileStorageError: the bytes could not be read.
        """
        if record.storage_ref is None:
            logger.error("File %s has no stored bytes", record.id)
            raise FileNotServedError
        try:
            chunks = await _primed(self._file_store.get_stream(record.storage_ref))
        except FILE_STORE_ERRORS as exc:
            logger.error("Failed to read blob for file %s (ref=%s): %s", record.id, record.storage_ref, exc)
            raise FileStorageError(f"Could not read the bytes of {record.id}") from exc
        return FileContent(chunks=chunks, filename=record.filename, mime_type=record.mime_type)

    async def staged_upload(self, file_id: str, scope: FileScope) -> StagedFile | None:
        """It answers whether or not the deployment serves the Files API, because it resolves a
        reference a request already holds.
        """
        async with self._uow:
            record = await self._files.live(file_id, scope.user_id, workspace_id=scope.workspace_id)
        if record is None or record.storage_ref is None:
            return None
        return StagedFile(record.id, record.filename, record.mime_type, record.storage_ref, record.expires_at)

    async def read_bytes(self, staged: StagedFile) -> bytes:
        return await self._file_store.get(staged.storage_ref)

    async def probe_staged_upload(self, staged: StagedFile) -> None:
        async with aclosing(self._file_store.get_stream(staged.storage_ref)) as chunks:
            await anext(chunks, None)

    async def discard(self, file_id: str, scope: FileScope) -> None:
        try:
            # One block for the read and the write, so nothing can discard the file between proving
            # the caller is served it and stamping the row.
            async with self._uow:
                record = await self._files.live(file_id, scope.user_id, workspace_id=scope.workspace_id)
                if record is None:
                    raise FileNotServedError
                storage_ref = record.storage_ref
                await self._files.soft_delete(record, datetime.now(UTC))
                await self._removal_listener.files_gone([file_id])
        except DATABASE_ERRORS as exc:
            logger.error("Failed to delete file %s: %s", file_id, exc)
            raise FileStorageError(f"Could not discard the file {file_id}") from exc

        await self._drop_blobs([storage_ref])

    async def at_path(self, path: str, scope: FileScope) -> FileObject:
        """Return the file served at ``path`` in the caller's workspace.

        Raises:
            InvalidFilePathError: ``path`` is not a usable path.
            FileNotServedError: nothing is served at ``path`` to this caller.
        """
        workspace_id = _path_workspace(scope)
        path = normalize_path(path)
        async with self._uow:
            record = await self._files.live_at_path(path, scope.owner, workspace_id)
        if record is None:
            raise FileNotServedError
        return record

    async def tree(
        self, scope: FileScope, *, prefix: str | None = None, limit: int = _MAX_TREE, cursor: str | None = None
    ) -> FileTreePage:
        """Return one page of the caller's path-addressed files under ``prefix``, in path order.

        ``cursor`` is a previous page's ``next_cursor``, and the page starts after it.

        Raises:
            InvalidFilePathError: ``prefix`` or ``cursor`` is not usable.
        """
        workspace_id = _path_workspace(scope)
        normalized = normalize_prefix(prefix)
        after = None if cursor is None else normalize_path(cursor)
        limit = max(1, min(limit, _MAX_TREE))
        async with self._uow:
            # One row past the page says whether another follows, without a count.
            records = await self._files.tree(scope.owner, workspace_id, prefix=normalized, limit=limit + 1, after=after)
        if len(records) <= limit:
            return FileTreePage(files=records, next_cursor=None)
        files = records[:limit]
        return FileTreePage(files=files, next_cursor=files[-1].path)

    async def discard_folder(self, path: str, scope: FileScope) -> tuple[str, int]:
        """Stop serving every file under the folder at ``path``, and return the folder and how many went.

        The rows are stamped in one commit, and their bytes removed after it.

        Raises:
            InvalidFilePathError: ``path`` is not a usable path.
            FileNotServedError: nothing is served under ``path`` to this caller.
        """
        workspace_id = _path_workspace(scope)
        folder = normalize_path(path)
        async with self._uow:
            refs = await self._files.retire_tree(scope.owner, workspace_id, prefix=f"{folder}/", at=datetime.now(UTC))
            if not refs:
                raise FileNotServedError
        await self._drop_blobs(refs)
        return folder, len(refs)

    async def discard_at(self, path: str, scope: FileScope) -> str:
        """Stop serving the file at ``path``, and return the path as stored.

        Raises:
            InvalidFilePathError: ``path`` is not a usable path.
            FileNotServedError: nothing is served at ``path`` to this caller.
        """
        workspace_id = _path_workspace(scope)
        normalized = normalize_path(path)
        try:
            async with self._uow:
                record = await self._files.live_at_path(normalized, scope.owner, workspace_id)
                if record is None:
                    raise FileNotServedError
                storage_ref = record.storage_ref
                await self._files.soft_delete(record, datetime.now(UTC))
        except DATABASE_ERRORS as exc:
            logger.error("Failed to delete the file at a path: %s", describe_database_error(exc))
            raise FileStorageError("Could not discard the file") from exc
        await self._drop_blobs([storage_ref])
        return record.path or normalized

    async def move(self, path: str, to: str, scope: FileScope) -> FileObject:
        """Serve the file at ``path`` at ``to`` instead, replacing whatever is there.

        A move that collides with a write landing at ``to`` is tried once more,
        so the last one to land wins.

        Raises:
            InvalidFilePathError: either path is not a usable path.
            FileNotServedError: nothing is served at ``path`` to this caller.
            FilePathTakenError: writes kept landing at ``to`` while this moved.
        """
        workspace_id = _path_workspace(scope)
        source, target = normalize_path(path), normalize_path(to)
        for attempt in range(_PATH_ATTEMPTS):
            try:
                async with self._uow:
                    record = await self._files.live_at_path(source, scope.owner, workspace_id)
                    if record is None:
                        raise FileNotServedError
                    retired: list[str] = []
                    if target != source:
                        retired = await self._files.move_path(
                            record, target, target.rsplit("/", 1)[-1], datetime.now(UTC)
                        )
            except FilePathTakenError:
                if attempt + 1 == _PATH_ATTEMPTS:
                    raise
                logger.info("A move collided with a write at its destination; trying again")
                continue
            await self._drop_blobs(retired)
            return record
        raise AssertionError("unreachable")  # pragma: no cover

    async def skills(self, scope: FileScope) -> list[SkillSummary]:
        """Every skill the caller keeps under ``skills/``, named by its folder, with what its ``SKILL.md`` says it does.

        A ``SKILL.md`` written since its row began recording its front matter is
        listed from the row; only an older one has its bytes read.
        """
        workspace_id = _path_workspace(scope)
        async with self._uow:
            records = await self._files.files_named(
                scope.owner, workspace_id, prefix=SKILLS_ROOT, name=SKILL_FILE, limit=_MAX_TREE
            )
        summaries: list[SkillSummary] = []
        for record in records:
            name = skill_name_of(record.path or "")
            if record.path is None or name is None:
                continue
            description = recorded_description(record.metadata_)
            if description is None:
                summary = summarize_skill(record.path, await self.read_text(record, max_bytes=MAX_SKILL_BYTES))
                if summary is not None:
                    summaries.append(summary)
                continue
            summaries.append(SkillSummary(name=name, description=description, path=record.path))
        return summaries

    async def skill(self, name: str, scope: FileScope) -> SkillDocument:
        """The skill ``name``'s instructions, and the paths of the other files it ships with.

        Raises:
            InvalidFilePathError: ``name`` cannot name a skill folder.
            FileNotServedError: the caller keeps no such skill.
        """
        record = await self.at_path(f"{SKILLS_ROOT}{name}/{SKILL_FILE}", scope)
        text = await self.read_text(record, max_bytes=MAX_SKILL_BYTES) or ""
        siblings = await self.tree(scope, prefix=f"{SKILLS_ROOT}{name}/")
        others = [r.path for r in siblings.files if r.id != record.id and r.path]
        return SkillDocument(instructions=text, files=others, more_files=siblings.next_cursor is not None)

    async def read_text(self, record: FileObject, *, max_bytes: int) -> str | None:
        """The file's bytes as UTF-8 text, or None when its type or bytes are not text or run past ``max_bytes``.

        Raises:
            FileStorageError: the bytes could not be read.
        """
        if record.storage_ref is None or record.bytes > max_bytes or not may_be_text(record.mime_type):
            return None
        try:
            data = await self._file_store.get(record.storage_ref)
        except FILE_STORE_ERRORS as exc:
            logger.error("Failed to read blob for file %s (ref=%s): %s", record.id, record.storage_ref, exc)
            raise FileStorageError(f"Could not read the bytes of {record.id}") from exc
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError:
            return None

    async def existing_output_ids(self, file_ids: Collection[str]) -> set[str]:
        async with self._uow:
            return await self._files.existing_ids(file_ids)

    async def available_output_ids(
        self, file_ids: Collection[str], *, user_id: str, workspace_id: uuid.UUID
    ) -> set[str] | None:
        try:
            async with asyncio.timeout(_OUTPUT_AVAILABILITY_TIMEOUT_SECONDS), self._uow:
                return await self._files.available_ids(file_ids, user_id=user_id, workspace_id=workspace_id)
        except DATABASE_ERRORS as exc:
            logger.warning("Could not check provider file availability: %s", describe_database_error(exc))
        except Exception as exc:  # noqa: BLE001 - an availability check must not fail the reply
            logger.warning("Could not check provider file availability: %s", type(exc).__name__)
        return None

    async def store_produced(self, output: NewOutput, chunks: AsyncIterator[bytes]) -> int:
        """The bytes go to a blob keyed on a fresh ID rather than ``output.file_id``, so two files
        recorded under one ID never share a blob.
        """
        storage_ref = await self._file_store.allocate(new_file_id())
        record = await self._reserve_produced(output, storage_ref)
        return await self._write(record, chunks)

    @staticmethod
    def require_provider_uploads(config: GatewayConfig) -> None:
        if not config.files_provider_upload_enabled or config.provider_account_pepper is None:
            raise ProviderUploadDisabledError

    async def prepare_provider_attachments(self, ids: Sequence[str], scope: FileScope) -> list[StagedFile]:
        if not ids:
            return []
        self.require_provider_uploads(self._config)
        attachments = []
        for file_id in dict.fromkeys(ids):
            staged = await self.staged_upload(file_id, scope)
            if staged is None:
                raise AttachedFileUnavailableError(file_id)
            try:
                await self.probe_staged_upload(staged)
            except FILE_STORE_ERRORS as exc:
                raise AttachedFileUnavailableError(file_id) from exc
            attachments.append(staged)
        return attachments

    async def provider_file_ids(
        self, files: Sequence[StagedFile], account: ProviderAccount, credential: ResolvedCredential
    ) -> dict[str, str]:
        """``credential`` must be the one the request dispatches with, because a copy exists only in
        the account that credential reaches.
        """
        return await self._provider_copies.file_ids_for(files, account, credential)

    def uploads_attachments(self, provider: LLMProvider | str | None) -> bool:
        return uploads_attachments(provider)

    async def attachment_uri(
        self,
        data: bytes,
        *,
        provider: LLMProvider,
        credential: ResolvedCredential,
        workspace_id: uuid.UUID | None,
        mime_type: str,
        filename: str,
    ) -> str:
        return await upload_attachment(
            self._provider_files,
            provider=provider,
            credential=credential,
            workspace_id=workspace_id,
            data=data,
            mime_type=mime_type,
            filename=filename,
        )

    async def has_reclaimable(self) -> bool:
        now = datetime.now(UTC)
        pending_before = now - _PENDING_GRACE
        async with self._uow:
            files = await self._files.reclaimable(batch_size=1, pending_before=pending_before, now=now)
            return bool(files) or await self._copies.has_removable(pending_before=pending_before, expired_before=now)

    async def sweep(self, *, batch_size: int, after: tuple[datetime, str] | None = None) -> SweepBatch:
        now = datetime.now(UTC)
        pending_before = now - _PENDING_GRACE
        async with self._uow:
            await self._copies.remove_stale_pending(pending_before=pending_before, limit=batch_size)
            await self._copies.remove_expired(expired_before=now, limit=batch_size)
            records = await self._files.reclaimable(batch_size=batch_size, pending_before=pending_before, after=after)
            # Claimed in the block that selected them, so a write that completes afterwards is
            # refused rather than served bytes about to go.
            selected = [(record.id, record.pending_since, record.deleted_at) for record in records]
            claimed = await self._files.claim(selected, now, pending_before=pending_before)
            await self._removal_listener.files_gone(claimed)
            # Read inside the block: after it commits, a row's attributes are
            # no longer loaded.
            candidates = [(record.id, record.storage_ref) for record in records if record.id in claimed]
            # The scan moves past every selected row, claimed or not, so one an upload took back
            # neither ends the pass nor is selected again.
            cursor = (records[-1].created_at, records[-1].id) if records else None
            seen = len(records)
        reclaimed: list[str] = []
        for file_id, storage_ref in candidates:
            try:
                if storage_ref is not None:
                    await self._file_store.delete(storage_ref)
            except FileNotFoundError:
                # An abandoned row may never have had bytes, and a blob already gone is the outcome
                # this wanted.
                pass
            except FILE_STORE_ERRORS as exc:
                logger.warning("File sweep could not remove bytes for %s: %s", file_id, exc)
                continue
            reclaimed.append(file_id)
        if reclaimed:
            async with self._uow:
                await self._files.remove_all(reclaimed)
            logger.info("File sweep reclaimed %d file(s)", len(reclaimed))
        return SweepBatch(reclaimed=len(reclaimed), seen=seen, cursor=cursor)

    async def _abandon(self, file_id: str, storage_ref: str | None) -> None:
        """The bytes go first: a row removed ahead of bytes that will not go is the orphan this
        order exists to stop.
        """
        if storage_ref is not None:
            try:
                await self._file_store.delete(storage_ref)
            except FileNotFoundError:
                pass
            except FILE_STORE_ERRORS as exc:
                logger.warning("Could not remove the bytes of the abandoned file %s: %s", file_id, exc)
                return
        try:
            async with self._uow:
                await self._files.remove_all([file_id])
        except DATABASE_ERRORS as exc:
            logger.warning(
                "Could not remove the row of the abandoned file %s: %s", file_id, describe_database_error(exc)
            )

    async def _drop_blobs(self, storage_refs: Collection[str | None]) -> None:
        """Remove the bytes of files whose rows a commit already stopped serving, best effort.

        A storage failure must not turn a completed write or delete into a
        failure: the row stays reclaimable, so the sweep takes what is left.
        """
        for storage_ref in storage_refs:
            if storage_ref is None:
                continue
            try:
                await self._file_store.delete(storage_ref)
            except FileNotFoundError:
                pass
            except FILE_STORE_ERRORS as exc:
                logger.warning("Could not remove the retired blob %s; the sweep will: %s", storage_ref, exc)

    async def _mark_stored(self, record: FileObject, size: int, metadata: dict[str, Any] | None = None) -> None:
        """Start serving a reserved file, now that its bytes are in the store, and drop the version it replaces.

        A write that collides with another landing at the same path is tried
        once more, so the last one to land wins.

        Raises:
            FileStorageError: the file is not served, because its reservation
                would not change or was reclaimed while the bytes were written.
            FilePathTakenError: writes kept landing at the path while this one did.
        """
        # Read now: a rollback below expires the instance.
        file_id, storage_ref = record.id, record.storage_ref
        for attempt in range(_PATH_ATTEMPTS):
            try:
                async with self._uow:
                    if attempt:
                        await self._files.reload(record)
                    # The version a path served until now goes in the same commit
                    # that serves this one, so a reader sees one or the other.
                    retired = await self._files.retire_path(record, datetime.now(UTC))
                    if not await self._files.mark_stored(record, size, metadata=metadata):
                        # Raised inside the block, so the retirement rolls back
                        # with it and the version it would have replaced stays.
                        raise _ReservationReclaimedError
            except FilePathTakenError:
                if attempt + 1 < _PATH_ATTEMPTS:
                    logger.info("File %s collided with another write at its path; trying again", file_id)
                    continue
                await self._abandon(file_id, storage_ref)
                raise
            except _ReservationReclaimedError:
                logger.warning("File %s was reclaimed while its bytes were being written", file_id)
                await self._abandon(file_id, storage_ref)
                raise FileStorageError(f"Could not record the file {file_id}") from None
            except DATABASE_ERRORS as exc:
                logger.error("Failed to record the stored bytes of file %s: %s", file_id, describe_database_error(exc))
                raise FileStorageError(f"Could not record the file {file_id}") from exc
            await self._drop_blobs(retired)
            return

    async def _position(self, cursor_id: str, listing: FileListing) -> tuple[datetime, str]:
        """Read with the tenant predicates only, so a cursor deleted or expired between two pages
        still says where the next page starts.
        """
        cursor = await self._files.any_owned(cursor_id, listing.scope.user_id, workspace_id=listing.scope.workspace_id)
        if cursor is None:
            if listing.dialect is FileDialect.ANTHROPIC:
                raise UnknownPageCursorError
            raise FileNotServedError
        return cursor.created_at, cursor.id

    async def _allowance(self, upload: NewFile) -> tuple[NewFile, int | None]:
        """Usage is read before the bytes flow, so two uploads racing for the last room can both
        land; the allowance is not an exact quota.
        """
        max_bytes = self._config.files_workspace_max_bytes
        max_files = self._config.files_workspace_max_files
        if max_bytes is None and max_files is None:
            return upload, None
        try:
            async with self._uow:
                workspace_id = upload.workspace_id
                if workspace_id is None:
                    workspace_id = await self._default_workspace()
                # Code-execution outputs are bounded per call and never refused, so they must not
                # lock a workspace out of uploading.
                count, used = await self._files.workspace_usage(
                    workspace_id, excluding_purpose=CODE_EXECUTION_OUTPUT_PURPOSE
                )
                # The file this upload replaces stops counting once it lands, so a
                # full workspace can still rewrite what it holds.
                if upload.path is not None:
                    replaced = await self._files.live_at_path(upload.path, upload.user_id, workspace_id)
                    if replaced is not None and replaced.purpose != CODE_EXECUTION_OUTPUT_PURPOSE:
                        count -= 1
                        used -= replaced.bytes or 0
        except DATABASE_ERRORS as exc:
            logger.error(
                "Failed to read file usage for workspace %s: %s", upload.workspace_id, describe_database_error(exc)
            )
            raise FileStorageError("Could not read the workspace's file usage") from exc
        if max_files is not None and count >= max_files:
            raise WorkspaceStorageFullError
        remaining = None if max_bytes is None else max_bytes - used
        if remaining is not None and remaining <= 0:
            raise WorkspaceStorageFullError
        return replace(upload, workspace_id=workspace_id), remaining

    async def _reserve(self, upload: NewFile, file_id: str, storage_ref: str) -> FileObject:
        now = datetime.now(UTC)
        try:
            async with self._uow:
                workspace_id = upload.workspace_id
                if workspace_id is None:
                    workspace_id = await self._default_workspace()
                # A shared-tree file has no owner to check.
                if upload.user_id is not None and not await self._files.owner_exists(upload.user_id):
                    raise FileOwnerNotFoundError(upload.user_id)
                record = FileObject(
                    id=file_id,
                    user_id=upload.user_id,
                    workspace_id=workspace_id,
                    filename=upload.filename or file_id,
                    path=upload.path,
                    mime_type=guess_mime_type(upload.filename, upload.content_type),
                    bytes=0,
                    purpose=upload.purpose,
                    storage_ref=storage_ref,
                    created_at=now,
                    pending_since=now,
                    # A file at a path is kept until it is deleted: retention is
                    # for uploads attached to a request, not a harness's skills.
                    expires_at=None if upload.path is not None else expiry_for(self._config, now),
                )
                await self._files.add(record)
        except DATABASE_ERRORS as exc:
            logger.error("Failed to reserve file metadata for %s: %s", file_id, exc)
            raise FileStorageError(f"Could not record the file {file_id}") from exc
        return record

    async def _reserve_produced(self, output: NewOutput, storage_ref: str) -> FileObject:
        now = datetime.now(UTC)
        record = FileObject(
            id=output.file_id,
            user_id=output.user_id,
            workspace_id=output.workspace_id,
            filename=output.filename,
            mime_type=output.mime_type,
            bytes=0,
            purpose=output.purpose,
            storage_ref=storage_ref,
            provider=output.provider,
            provider_instance=output.provider_instance,
            provider_container_id=output.provider_container_id,
            created_at=now,
            pending_since=now,
            expires_at=output.expires_at,
        )
        try:
            async with self._uow:
                await self._files.add(record)
        except DATABASE_ERRORS as exc:
            logger.error("Failed to reserve file metadata for %s: %s", output.file_id, exc)
            raise FileStorageError(f"Could not record the file {output.file_id}") from exc
        return record

    async def _write(
        self,
        record: FileObject,
        chunks: AsyncIterator[bytes],
        *,
        skill_text: _Captured | None = None,
    ) -> int:
        """Write a reserved file's bytes and serve it, or give the reservation back.

        Returns the size served. Zero means ``chunks`` carried nothing, and the
        reservation has been given back. ``skill_text`` holds the bytes of a
        ``SKILL.md`` as they were written, whose front matter the row records.

        Raises:
            ValueError: ``record`` has no storage reference to write at.
            FileStorageError: the bytes landed but the file could not be served.
            Whatever ``chunks`` raises, once the reservation is given back.
        """
        if record.storage_ref is None:
            msg = f"File {record.id} has no storage reference to write at"
            raise ValueError(msg)
        try:
            size = await self._file_store.put_stream(record.storage_ref, chunks)
        except BaseException:
            await self._abandon(record.id, record.storage_ref)
            raise
        if size == 0:
            await self._abandon(record.id, record.storage_ref)
            return 0
        # Outside the guard above: a stamp whose outcome is unknown may have
        # served the row, and a served row keeps its bytes.
        metadata = None if skill_text is None else skill_metadata(skill_text.text())
        await self._mark_stored(record, size, metadata)
        return size


# How many times a write or a move tries to land at a path another is landing at.
_PATH_ATTEMPTS = 2


class _ReservationReclaimedError(Exception):
    """The sweep took a reservation while its bytes were being written."""


class _Captured:
    """The first bytes of an upload, kept as they flow past, for a file small enough to read whole."""

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._data = bytearray()
        self._overflowed = False

    async def tee(self, chunks: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
        """Yield ``chunks`` unchanged, keeping them while they fit."""
        async for chunk in chunks:
            if not self._overflowed:
                if len(self._data) + len(chunk) > self._limit:
                    self._overflowed = True
                    self._data.clear()
                else:
                    self._data.extend(chunk)
            yield chunk

    def text(self) -> str | None:
        """The bytes kept, as UTF-8 text, or None when they ran past the limit or are not UTF-8."""
        if self._overflowed:
            return None
        try:
            return self._data.decode("utf-8")
        except UnicodeDecodeError:
            return None


def _path_workspace(scope: FileScope) -> uuid.UUID:
    """The workspace a path is resolved in.

    Raises:
        FilePathNeedsWorkspaceError: the caller acts in no single workspace.
    """
    if scope.workspace_id is None:
        raise FilePathNeedsWorkspaceError
    return scope.workspace_id


async def _capped(chunks: AsyncIterator[bytes], max_bytes: int) -> AsyncIterator[bytes]:
    """The cap is applied as bytes flow into the store, so an oversized upload is never held whole."""
    total = 0
    async for chunk in chunks:
        total += len(chunk)
        if total > max_bytes:
            raise UploadTooLargeError(max_bytes)
        yield chunk


async def _within_allowance(chunks: AsyncIterator[bytes], allowance: int) -> AsyncIterator[bytes]:
    total = 0
    async for chunk in chunks:
        total += len(chunk)
        if total > allowance:
            raise WorkspaceStorageFullError
        yield chunk


async def _primed(chunks: AsyncGenerator[bytes, None]) -> AsyncGenerator[bytes, None]:
    try:
        first: bytes | None = await chunks.__anext__()
    except StopAsyncIteration:
        first = None

    async def _rest() -> AsyncGenerator[bytes, None]:
        # A reader that stops early closes the outer generator but not ``chunks``, so without this
        # try/finally the store's file handle leaks.
        try:
            if first is not None:
                yield first
                async for chunk in chunks:
                    yield chunk
        finally:
            await chunks.aclose()

    return _rest()
