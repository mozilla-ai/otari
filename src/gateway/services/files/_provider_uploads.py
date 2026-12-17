"""A provider that answers with a longer expiry than asked has the copy taken back, because the rule
is about what exists rather than what was asked.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from any_llm import LLMProvider

from gateway.core.config import GatewayConfig
from gateway.core.database import DATABASE_ERRORS
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.files_exceptions import (
    AttachedFileExpiresTooSoonError,
    ProviderCopyNotRecordedError,
    ProviderUploadDisabledError,
    ProviderUploadFailedError,
)
from gateway.log_config import logger
from gateway.models.files import FileProviderCopy
from gateway.ports.file_storage_port import FILE_STORE_ERRORS
from gateway.ports.provider_file_port import ProviderFileSession
from gateway.repositories.files import FileProviderCopyRepository
from gateway.services.files._provider_files import minimum_copy_lifetime
from gateway.services.files._staging import StagedFile
from gateway.types.provider_account import ProviderAccount, ResolvedCredential

if TYPE_CHECKING:
    from gateway.services.files._service import FileBackends

# A copy expiring while the model's code is still running leaves that code without its input, which
# costs more than the upload saved.
_REUSE_MARGIN = timedelta(minutes=5)

# The provider counts a copy's life from acceptance, so a copy capped by its file's expiry is asked
# for this much less.
_ACCEPT_SLACK = timedelta(minutes=1)

_RESERVE_ERRORS: tuple[type[BaseException], ...] = (ProviderCopyNotRecordedError, *DATABASE_ERRORS)


def _as_utc(value: datetime) -> datetime:
    return value.astimezone(UTC) if value.tzinfo is not None else value.replace(tzinfo=UTC)


class ProviderCopies:
    def __init__(
        self, uow: UnitOfWork, copies: FileProviderCopyRepository, backends: FileBackends, config: GatewayConfig
    ) -> None:
        self._uow = uow
        self._copies = copies
        self._file_store = backends.storage
        self._provider_files = backends.provider_files
        self._config = config

    async def file_ids_for(
        self, files: Sequence[StagedFile], account: ProviderAccount, credential: ResolvedCredential
    ) -> dict[str, str]:
        if not self._config.files_provider_upload_enabled:
            raise ProviderUploadDisabledError
        if not files:
            return {}
        recorded = await self._usable(files, account)
        # Checked before any upload, so a refusal leaves no new copy behind. A usable recorded
        # copy needs no new one, and a file too short to copy can still reuse one.
        for staged in files:
            copy = recorded.get(staged.file_id)
            if copy is None or copy.provider_file_id is None:
                self._lifetime(staged, account, datetime.now(UTC))
        try:
            client = self._provider_files.open_session(
                provider=account.provider, instance=account.instance, credential=credential
            )
        except LookupError as exc:
            logger.warning("Provider %s cannot hold copies of attached files: %s", account.provider.value, exc)
            raise ProviderUploadFailedError from exc
        ids: dict[str, str] = {}
        try:
            held: dict[str, tuple[FileProviderCopy, str]] = {}
            for staged in files:
                copy = recorded.get(staged.file_id)
                if copy is not None and copy.provider_file_id is not None:
                    if await client.holds(copy.provider_file_id):
                        held[staged.file_id] = (copy, copy.provider_file_id)
                        continue
                    # The provider dropped the copy before its expiry; one fresh copy replaces it.
                    self._note_dropped(staged, account)
                    await self._cancel(copy.id, staged)
                    self._lifetime(staged, account, datetime.now(UTC))
            uploaded = False
            for staged in files:
                if staged.file_id not in held:
                    ids[staged.file_id] = await self._copy(client, staged, account)
                    uploaded = True
                    continue
                copy, provider_file_id = held[staged.file_id]
                # A copy can be dropped while an earlier file uploads. One too short to copy again
                # is passed on, since a refusal has to come before any upload.
                if (
                    uploaded
                    and self._copy_ttl(staged, account, datetime.now(UTC)) is not None
                    and not await client.holds(provider_file_id)
                ):
                    self._note_dropped(staged, account)
                    await self._cancel(copy.id, staged)
                    ids[staged.file_id] = await self._copy(client, staged, account)
                    continue
                ids[staged.file_id] = provider_file_id
        finally:
            await client.aclose()
        return ids

    def _note_dropped(self, staged: StagedFile, account: ProviderAccount) -> None:
        logger.info("Provider %s no longer holds the copy of file %s", account.provider.value, staged.file_id)

    async def _usable(self, files: Sequence[StagedFile], account: ProviderAccount) -> dict[str, FileProviderCopy]:
        try:
            async with self._uow:
                return await self._copies.usable(
                    [staged.file_id for staged in files],
                    account.identity,
                    expiring_after=datetime.now(UTC) + _REUSE_MARGIN,
                )
        except DATABASE_ERRORS as exc:
            logger.warning("Could not read the provider copies of %d file(s): %s", len(files), exc)
            raise ProviderUploadFailedError from exc

    async def _copy(self, client: ProviderFileSession, staged: StagedFile, account: ProviderAccount) -> str:
        copy_id = await self._reserve(staged, account)
        try:
            provider_file_id, expires_at = await self._upload(client, staged, account)
        except BaseException:
            await self._cancel(copy_id, staged)
            raise
        try:
            async with self._uow:
                confirmed = await self._copies.confirm(
                    copy_id, provider_file_id=provider_file_id, expires_at=expires_at
                )
        except DATABASE_ERRORS as exc:
            # The provider holds a copy only a pending row names; the row stays pending until stale
            # and the copy expires on its own.
            logger.warning("Could not confirm the copy of file %s: %s", staged.file_id, exc)
            raise ProviderUploadFailedError from exc
        if not confirmed:
            removed = await client.discard(provider_file_id)
            logger.warning(
                "The reservation for the copy of file %s was gone before it was confirmed; %s",
                staged.file_id,
                "removed the copy" if removed else "the copy could not be removed",
            )
            raise ProviderUploadFailedError
        return provider_file_id

    async def _reserve(self, staged: StagedFile, account: ProviderAccount) -> uuid.UUID:
        copy = FileProviderCopy(
            id=uuid.uuid4(),
            file_id=staged.file_id,
            account_identity=account.identity,
            provider=account.provider.value,
            provider_instance=account.instance,
            credential_workspace_id=account.workspace_id,
            pending_since=datetime.now(UTC),
        )
        try:
            async with self._uow:
                await self._copies.reserve(copy)
        except _RESERVE_ERRORS as exc:
            logger.warning("Could not reserve a copy of file %s: %s", staged.file_id, exc)
            raise ProviderUploadFailedError from exc
        return copy.id

    async def _cancel(self, copy_id: uuid.UUID, staged: StagedFile) -> None:
        try:
            async with self._uow:
                await self._copies.cancel(copy_id)
        except DATABASE_ERRORS as exc:
            logger.warning("Could not cancel the reserved copy of file %s: %s", staged.file_id, exc)

    def _copy_ttl(self, staged: StagedFile, account: ProviderAccount, now: datetime) -> timedelta | None:
        """A copy outliving its file would leave the provider holding something Otari no longer
        serves and can no longer reach.
        """
        ttl = timedelta(hours=self._config.files_provider_upload_ttl_hours)
        if account.provider is LLMProvider.OPENAI:
            ttl = min(ttl, timedelta(days=30))
        if staged.expires_at is not None:
            ttl = min(ttl, _as_utc(staged.expires_at) - now - _ACCEPT_SLACK)
        if ttl < minimum_copy_lifetime(account.provider) or ttl <= _REUSE_MARGIN:
            return None
        return ttl

    def _lifetime(self, staged: StagedFile, account: ProviderAccount, now: datetime) -> timedelta:
        ttl = self._copy_ttl(staged, account, now)
        if ttl is None:
            logger.warning(
                "File %s has less life left than provider %s will hold a copy for; "
                "files_retention_hours must exceed that floor for a copy to be possible",
                staged.file_id,
                account.provider.value,
            )
            raise AttachedFileExpiresTooSoonError
        return ttl

    async def _upload(
        self, client: ProviderFileSession, staged: StagedFile, account: ProviderAccount
    ) -> tuple[str, datetime]:
        try:
            data = await self._file_store.get(staged.storage_ref)
        except FILE_STORE_ERRORS as exc:
            logger.warning(
                "Could not read file %s to copy it to provider %s: %s", staged.file_id, account.provider.value, exc
            )
            raise ProviderUploadFailedError from exc
        # Measured after the blob read, because the provider starts the copy's life when it accepts
        # the upload.
        now = datetime.now(UTC)
        ttl = self._lifetime(staged, account, now)
        receipt = await client.upload(
            data, filename=staged.filename, mime_type=staged.mime_type, expires_in=int(ttl.total_seconds())
        )
        expires_at = _as_utc(receipt.expires_at) if receipt.expires_at else now + ttl
        if staged.expires_at is not None and expires_at > _as_utc(staged.expires_at):
            await self._discard_an_overlong_copy(client, staged, account, receipt.file_id, expires_at)
        return receipt.file_id, expires_at

    async def _discard_an_overlong_copy(
        self,
        client: ProviderFileSession,
        staged: StagedFile,
        account: ProviderAccount,
        provider_file_id: str,
        expires_at: datetime,
    ) -> None:
        """Otari asks for an expiry and cannot make a provider honor it, so a copy that would
        outlive the file is taken back.
        """
        removed = await client.discard(provider_file_id)
        logger.warning(
            "Provider %s would hold its copy of file %s until %s, past the file's own expiry; %s",
            account.provider.value,
            staged.file_id,
            expires_at.isoformat(),
            "removed it" if removed else "it could not be removed",
        )
        raise ProviderUploadFailedError
