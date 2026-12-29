from __future__ import annotations

import asyncio
import contextlib
import mimetypes
import uuid
from collections.abc import AsyncIterator, Collection, Mapping
from dataclasses import dataclass
from typing import Any

from any_llm import LLMProvider

from gateway.core.config import GatewayConfig
from gateway.core.database import DATABASE_ERRORS, describe_database_error
from gateway.core.media_types import guess_mime_type
from gateway.exceptions.files_exceptions import FileOverBudgetError, ProviderFileUnavailableError
from gateway.log_config import logger
from gateway.models.files import new_file_id
from gateway.ports.provider_file_port import ProviderFileSession
from gateway.services.files._metadata import expiry_for
from gateway.services.files._provider_files import produced_files_for, store_inline_outputs
from gateway.services.files._service import FileBackends, FileService, NewOutput
from gateway.services.files._staging import CODE_EXECUTION_OUTPUT_PURPOSE, StagedFile
from gateway.services.provider_kwargs import effective_credential
from gateway.types.provider_file import ProviderFile

_COPY_SETUP_ERRORS: tuple[type[BaseException], ...] = (LookupError, ValueError)


@dataclass(frozen=True)
class _ProducedBy:
    provider: str
    instance: str


class SandboxFileBridge:
    """Transfers run outside the Files service's database transactions."""

    def __init__(
        self,
        *,
        backends: FileBackends,
        config: GatewayConfig,
        files: FileService,
        user_id: str,
        workspace_id: uuid.UUID,
        inputs: list[StagedFile],
        base_url: str | None = None,
    ) -> None:
        self._file_store = backends.storage
        self._provider_files = backends.provider_files
        self._config = config
        self._files = files
        self._user_id = user_id
        self._workspace_id = workspace_id
        self.inputs = inputs
        self.base_url = base_url
        # A separate allowance from Otari's sandbox, which spends its own through ``store_output``.
        self._provider_files_left = self.max_output_files
        self._provider_bytes_left = self.max_output_bytes
        # A provider that merely refused is left unsettled, so a later event naming the same file
        # retries it.
        self._provider_files_settled: set[str] = set()
        self._provider_copy_deadline: float | None = None

    @property
    def max_output_files(self) -> int:
        return self._config.files_output_max_files

    @property
    def max_output_bytes(self) -> int:
        return min(self._config.files_output_max_bytes, self._config.files_max_bytes)

    async def read_input(self, staged: StagedFile) -> bytes:
        return await self._file_store.get(staged.storage_ref)

    async def store_output(self, filename: str, chunks: AsyncIterator[bytes]) -> str | None:
        """Streams into the store, so a produced file is never held whole."""
        file_id = new_file_id()
        size = await self._files.store_produced(
            NewOutput(
                file_id=file_id,
                user_id=self._user_id,
                workspace_id=self._workspace_id,
                filename=filename,
                mime_type=guess_mime_type(filename),
                purpose=CODE_EXECUTION_OUTPUT_PURPOSE,
                expires_at=expiry_for(self._config),
            ),
            chunks,
        )
        return file_id if size else None

    async def store_provider_output(self, data: bytes, mime_type: str) -> str | None:
        """``None`` when the caps are spent or the store refused it, since a lost file is a smaller
        failure than a lost reply.
        """
        if self._provider_files_left <= 0 or len(data) > self._provider_bytes_left:
            logger.warning("Provider output of %d bytes skipped: over what this request may still store", len(data))
            return None
        filename = f"output-{uuid.uuid4().hex[:12]}{mimetypes.guess_extension(mime_type) or ''}"

        async def chunks() -> AsyncIterator[bytes]:
            yield data

        try:
            file_id = await self.store_output(filename, chunks())
        except Exception as exc:  # noqa: BLE001 - a file that cannot be stored must not fail the reply
            # The class only: a storage backend's error can carry its paths and settings.
            logger.warning("Could not store a %d byte provider output: %s", len(data), type(exc).__name__)
            return None
        if file_id is not None:
            self._provider_files_left -= 1
            self._provider_bytes_left -= len(data)
        return file_id

    @staticmethod
    def produced_files(dialect: str, reply: Any) -> list[ProviderFile]:
        return produced_files_for(dialect, reply)

    async def available_output_ids(self, file_ids: Collection[str]) -> set[str] | None:
        return await self._files.available_output_ids(file_ids, user_id=self._user_id, workspace_id=self._workspace_id)

    async def store_inline_outputs(self, dialect: str, reply: Any) -> None:
        await store_inline_outputs(dialect, reply, self.store_provider_output)

    async def copy_provider_files(
        self, files: list[ProviderFile], *, provider: str, provider_instance: str, call_kwargs: Mapping[str, Any]
    ) -> None:
        """Files are read back with the credential in ``call_kwargs``, since that is the account
        they are in; a failed copy never raises.
        """
        new = list({file.file_id: file for file in files if file.file_id not in self._provider_files_settled}.values())
        if not new:
            return
        # The session holds a provider connection from the moment it opens, so it is registered for
        # closing before anything that can fail.
        async with contextlib.AsyncExitStack() as stack:
            try:
                member = LLMProvider(provider)
                if not self._provider_files.serves(member):
                    # Otari cannot read this provider's files back at all, so a later event will fare no better.
                    self._provider_files_settled.update(file.file_id for file in new)
                    return
                client = self._provider_files.open_session(
                    provider=member, instance=provider_instance, credential=effective_credential(member, call_kwargs)
                )
                await stack.enter_async_context(contextlib.aclosing(client))
                known = await self._files.existing_output_ids([file.file_id for file in new])
            except DATABASE_ERRORS as exc:
                logger.warning("Not copying %d %s file(s): %s", len(new), provider, describe_database_error(exc))
                return
            except _COPY_SETUP_ERRORS as exc:
                logger.warning("Not copying %d %s file(s): %s", len(new), provider, exc)
                return
            except Exception:  # noqa: BLE001 - a copy failure must not fail the reply
                logger.exception("Not copying %d %s file(s)", len(new), provider)
                return
            # An id that already has a row is somebody's stored file; a second copy would duplicate
            # the row or overwrite another owner's.
            self._provider_files_settled.update(known)
            pending = [file for file in new if file.file_id not in known]
            await self._copy_batch(client, pending, _ProducedBy(provider, provider_instance))

    async def _copy_batch(self, client: ProviderFileSession, pending: list[ProviderFile], source: _ProducedBy) -> None:
        if len(pending) > self._provider_files_left:
            logger.warning(
                "%s named %d files to copy; %d may still be stored for this request",
                source.provider,
                len(pending),
                self._provider_files_left,
            )
        loop = asyncio.get_running_loop()
        if self._provider_copy_deadline is None:
            self._provider_copy_deadline = loop.time() + self._config.files_provider_copy_max_sec
        for file in pending:
            # "No bytes left" and "no time left" are different operator problems with different
            # knobs, so each is reported on its own.
            if self._provider_files_left <= 0:
                logger.warning("%s file %s skipped: the request's file count is spent", source.provider, file.file_id)
                self._provider_files_settled.add(file.file_id)
                continue
            if self._provider_bytes_left <= 0:
                logger.warning("%s file %s skipped: the request's byte budget is spent", source.provider, file.file_id)
                self._provider_files_settled.add(file.file_id)
                continue
            if loop.time() >= self._provider_copy_deadline:
                logger.warning("%s file %s skipped: the request's copy time is spent", source.provider, file.file_id)
                self._provider_files_settled.add(file.file_id)
                continue
            window = asyncio.timeout_at(self._provider_copy_deadline)
            try:
                async with window:
                    size = await self._copy_provider_file(client, file, self._provider_bytes_left, source)
            except FileOverBudgetError:
                logger.warning(
                    "%s file %s skipped: over the %d bytes left for this request",
                    source.provider,
                    file.file_id,
                    self._provider_bytes_left,
                )
                self._provider_files_settled.add(file.file_id)
            except ProviderFileUnavailableError as exc:
                # Left unsettled on purpose: a Responses stream names the same file in up to four
                # events, so the next one retries it.
                logger.warning("Could not copy %s file %s: %s", source.provider, file.file_id, exc)
            except Exception:  # noqa: BLE001 - one file that cannot be copied must not stop the rest
                if window.expired():
                    logger.warning(
                        "%s file %s skipped: the copy ran past its time limit", source.provider, file.file_id
                    )
                else:
                    logger.exception("Could not copy %s file %s", source.provider, file.file_id)
            else:
                # Only a stored file spends a slot, so a provider having a bad minute or an empty
                # file does not cost later files their allowance.
                if size:
                    self._provider_files_left -= 1
                    self._provider_bytes_left -= size
                self._provider_files_settled.add(file.file_id)

    async def _copy_provider_file(
        self, client: ProviderFileSession, file: ProviderFile, budget: int, source: _ProducedBy
    ) -> int:
        """A copy that fails or arrives empty is not recorded, so a later request can try the same
        file again.
        """
        filename = file.filename or await client.filename_of(file.file_id) or file.file_id
        output = NewOutput(
            file_id=file.file_id,
            user_id=self._user_id,
            workspace_id=self._workspace_id,
            filename=filename,
            mime_type=guess_mime_type(filename),
            purpose=CODE_EXECUTION_OUTPUT_PURPOSE,
            expires_at=expiry_for(self._config),
            provider=source.provider,
            provider_instance=source.instance,
            provider_container_id=file.container_id,
        )
        async with contextlib.aclosing(client.read(file, budget_bytes=budget)) as chunks:
            return await self._files.store_produced(output, chunks)
