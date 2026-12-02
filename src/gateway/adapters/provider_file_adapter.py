"""The core ``ProviderFilePort``: a provider's files API reached through any-llm."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator
from contextlib import AbstractAsyncContextManager
from functools import cached_property

import httpx
import httpx2
from anthropic import AnthropicError
from any_llm import AnyLLM, LLMProvider
from any_llm.exceptions import AnyLLMError
from any_llm.types.files import AsyncFileDownload
from openai import OpenAIError
from pydantic import ValidationError

from gateway.exceptions.files_exceptions import (
    FileOverBudgetError,
    ProviderFileUnavailableError,
    ProviderUploadFailedError,
)
from gateway.log_config import logger
from gateway.ports.provider_file_port import ProviderFilePort, ProviderFileSession
from gateway.types.provider_account import ResolvedCredential
from gateway.types.provider_file import ProviderCopyReceipt, ProviderFile

__all__ = ["AnyLlmProviderFiles"]

# How long to wait on the provider for a connection or for the next chunk.
_TIMEOUT = httpx.Timeout(30.0)
# Anthropic's SDK accepts only an httpx2 client, OpenAI's only an httpx one.
_HTTPX2_TIMEOUT = httpx2.Timeout(30.0)

# The providers whose files this adapter reads and writes.
_FILE_PROVIDERS = frozenset({LLMProvider.ANTHROPIC, LLMProvider.OPENAI})

# How a file call fails. any-llm raises its own error, or re-raises the provider
# SDK's while unified exceptions are off.
_FILE_CALL_ERRORS = (AnyLLMError, AnthropicError, OpenAIError, httpx.HTTPError, httpx2.HTTPError, ValidationError)

_NOT_FOUND = 404

# The providers a request references a large attachment in by URI, once it is in their storage.
_ATTACHMENT_PROVIDERS = frozenset({LLMProvider.GEMINI})
# How long one call to put an attachment there may take, and how long to wait for
# the provider to finish processing it (video and large PDFs are processed before
# they can be referenced), asking this often.
_ATTACHMENT_CALL_SECONDS = 120.0
_PROCESSING_SECONDS = 120.0
_POLL_SECONDS = 1.0


class AnyLlmProviderFiles(ProviderFilePort):
    """The files providers hold, through any-llm.

    Sessions over Anthropic and OpenAI files, and Gemini attachment uploads.
    """

    def serves(self, provider: LLMProvider) -> bool:
        return provider in _FILE_PROVIDERS

    def open_session(
        self, *, provider: LLMProvider, instance: str, credential: ResolvedCredential
    ) -> ProviderFileSession:
        return _AnyLlmFileSession(provider=provider, provider_instance=instance, credential=credential)

    async def upload_attachment(
        self, *, provider: LLMProvider, credential: ResolvedCredential, data: bytes, filename: str, mime_type: str
    ) -> str:
        if provider not in _ATTACHMENT_PROVIDERS:
            logger.warning("Provider %s reads no attachment by URI", provider.value)
            raise ProviderUploadFailedError
        try:
            llm = AnyLLM.create(
                provider.value,
                **{
                    **credential.client_args,
                    "api_key": credential.api_key,
                    "api_base": credential.api_base,
                    "timeout": _ATTACHMENT_CALL_SECONDS,
                },
            )
            metadata = await llm.aupload_file(data, filename=filename or None, mime_type=mime_type)
            deadline = time.monotonic() + _PROCESSING_SECONDS
            while metadata.status == "PROCESSING" and time.monotonic() < deadline:
                await asyncio.sleep(_POLL_SECONDS)
                metadata = await llm.aretrieve_file(metadata.id)
        except Exception as exc:  # noqa: BLE001 - the Gemini SDK can raise its own error types
            # The class and status only: a provider's error body can echo what it was sent.
            logger.warning(
                "Provider %s refused an attachment: %s (status %s)",
                provider.value,
                type(exc).__name__,
                getattr(exc, "status_code", None) or getattr(exc, "code", None),
            )
            raise ProviderUploadFailedError from exc
        uri = (metadata.model_extra or {}).get("uri")
        if metadata.status not in (None, "ACTIVE") or not isinstance(uri, str) or not uri:
            logger.warning(
                "Provider %s left attachment %s unusable (state %s)", provider.value, metadata.id, metadata.status
            )
            raise ProviderUploadFailedError
        return uri


def _declared_size(download: AsyncFileDownload) -> int:
    """The size the provider announced, or ``0`` when it announced none.

    ``AsyncFileDownload`` promises a plain mapping, so the name is matched
    case-insensitively rather than relying on HTTP-aware header lookup.
    """
    for name, value in download.headers.items():
        if name.lower() == "content-length" and value.isdigit():
            return int(value)
    return 0


def _refusal_detail(exc: Exception) -> str:
    """The HTTP status a provider refused with, as a trailing clause, or nothing when it carried none.

    NOTE: an endpoint that answers a download with a redirect is refused rather
    than followed, and reads as an ordinary status here.
    """
    status = getattr(exc, "status_code", None)
    return f" (HTTP {status})" if isinstance(status, int) else ""


class _AnyLlmFileSession(ProviderFileSession):
    """Reads and writes one provider account's files through any-llm, with the credential that reaches it.

    Owns the connection its calls run on unless the credential carries one, and
    a caller closes it with :meth:`aclose` either way once it has read
    everything it wants.
    """

    def __init__(self, *, provider: LLMProvider, provider_instance: str, credential: ResolvedCredential) -> None:
        if provider not in _FILE_PROVIDERS:
            raise LookupError(f"otari cannot read files back from provider '{provider.value}'")
        self._provider = provider
        self._provider_instance = provider_instance
        self._credential = credential
        # Handing this client to the provider SDK replaces the one it would have
        # built, whose own default is to follow the redirect a download can answer with.
        # A credential that carries a client is dialed through it: for an endpoint a
        # tenant chose, that is the pinned one, which checks every address and follows
        # no redirect. It is shared, so it is used as it is and left open.
        given = credential.client_args.get("http_client")
        self._owns_connection = given is None
        self._timeout: httpx.Timeout | httpx2.Timeout
        self._connection: httpx.AsyncClient | httpx2.AsyncClient
        if provider is LLMProvider.ANTHROPIC:
            self._timeout = _HTTPX2_TIMEOUT
            self._connection = (
                given if given is not None else httpx2.AsyncClient(timeout=_HTTPX2_TIMEOUT, follow_redirects=True)
            )
        else:
            self._timeout = _TIMEOUT
            self._connection = (
                given if given is not None else httpx.AsyncClient(timeout=_TIMEOUT, follow_redirects=True)
            )

    @property
    def provider(self) -> str:
        return self._provider.value

    @property
    def provider_instance(self) -> str:
        return self._provider_instance

    @cached_property
    def _llm(self) -> AnyLLM:
        """The any-llm instance this client's file operations run on."""
        return AnyLLM.create(
            self._provider.value,
            **{
                **self._credential.client_args,
                "api_key": self._credential.api_key,
                "api_base": self._credential.api_base,
                # The connection and the budget a read runs under belong to this
                # client, so an instance's own transport settings do not reach
                # them. A caller shares one deadline across every file it reads,
                # so a retry or a longer wait here spends the time the files
                # after this one need.
                "http_client": self._connection,
                "timeout": self._timeout,
                "max_retries": 0,
            },
        )

    async def aclose(self) -> None:
        """Release the connection this client reads over, and do nothing for one it was handed.

        A release that fails is logged rather than raised, because the caller has
        already read whatever it came for and can do nothing about it.
        """
        if not self._owns_connection:
            return
        try:
            await self._connection.aclose()
        except (httpx.HTTPError, httpx2.HTTPError, RuntimeError):
            logger.exception("Could not release the %s connection", self.provider)

    async def upload(self, data: bytes, *, filename: str, mime_type: str, expires_in: int) -> ProviderCopyReceipt:
        """Store ``data`` at the provider for ``expires_in`` seconds, and return what it recorded.

        The provider expires the copy itself, which is what keeps Otari's store
        the one place a file is kept indefinitely.

        Raises:
            ProviderUploadFailedError: the provider refused the copy, has no
                files API, or could not be reached.
        """
        try:
            options = {"purpose": "user_data"} if self._provider is LLMProvider.OPENAI else {}
            metadata = await self._llm.aupload_file(
                data, filename=filename, mime_type=mime_type, expires_in=expires_in, **options
            )
        except (*_FILE_CALL_ERRORS, NotImplementedError) as exc:
            # The class and status only: a provider's error body can echo what it was sent.
            logger.warning(
                "Provider %s refused a copy of %s: %s (status %s)",
                self.provider,
                filename,
                type(exc).__name__,
                getattr(exc, "status_code", None),
            )
            raise ProviderUploadFailedError from exc
        return ProviderCopyReceipt(file_id=metadata.id, expires_at=metadata.expires_at)

    async def discard(self, file_id: str) -> bool:
        """Remove a file this client put at the provider, and say whether it is gone.

        False rather than raising, because a copy that cannot be removed expires
        at the provider on its own.
        """
        try:
            await self._llm.adelete_file(file_id)
        except (*_FILE_CALL_ERRORS, NotImplementedError) as exc:
            logger.warning("Could not remove %s file %s: %s", self.provider, file_id, exc)
            return False
        return True

    async def holds(self, file_id: str) -> bool:
        """Whether the provider still holds ``file_id``, which only a not-found answer denies."""
        try:
            await self._llm.aretrieve_file(file_id)
        except (*_FILE_CALL_ERRORS, NotImplementedError) as exc:
            if getattr(exc, "status_code", None) == _NOT_FOUND:
                return False
            logger.warning("Could not ask %s whether it holds %s: %s", self.provider, file_id, type(exc).__name__)
        return True

    async def filename_of(self, file_id: str) -> str | None:
        """The file's name, from Anthropic's file metadata.

        Anthropic's result block leaves the name out.
        ``None`` for any other provider, or when the lookup fails.
        """
        if self._provider is not LLMProvider.ANTHROPIC:
            return None
        try:
            metadata = await self._llm.aretrieve_file(file_id)
        except _FILE_CALL_ERRORS as exc:
            logger.warning("Could not read %s metadata for %s: %s", self.provider, file_id, exc)
            return None
        except Exception:  # noqa: BLE001 - a missing name is not a failure, so no exception escapes
            logger.exception("Unexpected failure reading %s metadata for %s", self.provider, file_id)
            return None
        return metadata.filename or None

    async def read(self, file: ProviderFile, *, budget_bytes: int) -> AsyncGenerator[bytes, None]:
        """Stream one file's bytes, raising :class:`FileOverBudgetError` past ``budget_bytes``.

        A declared size past the budget is refused before a byte is read, when the provider sends one.
        Raises :class:`ProviderFileUnavailableError` when the provider cannot serve the file.
        """
        try:
            async with self._open(file) as download:
                if _declared_size(download) > budget_bytes:
                    raise FileOverBudgetError
                total = 0
                async for chunk in download:
                    total += len(chunk)
                    if total > budget_bytes:
                        raise FileOverBudgetError
                    yield chunk
        except _FILE_CALL_ERRORS as exc:
            raise ProviderFileUnavailableError(
                f"{self.provider} could not serve file {file.file_id}{_refusal_detail(exc)}"
            ) from exc

    def _open(self, file: ProviderFile) -> AbstractAsyncContextManager[AsyncFileDownload]:
        if self._provider is LLMProvider.ANTHROPIC:
            return self._llm.adownload_file(file.file_id)
        # OpenAI keys a container file on its container as well as its ID, and
        # without one any-llm would read the unrelated Files API instead.
        if not file.container_id:
            raise ProviderFileUnavailableError(f"openai file {file.file_id} names no container to read it from")
        return self._llm.adownload_file(file.file_id, container_id=file.container_id)
