"""A provider-native feature names files only by provider-issued IDs, so an Otari file is copied
there and a provider-produced file read back.
"""

from collections.abc import AsyncGenerator
from typing import Protocol

from any_llm import LLMProvider

from gateway.types.provider_account import ResolvedCredential
from gateway.types.provider_file import ProviderCopyReceipt, ProviderFile

__all__ = ["ProviderFilePort", "ProviderFileSession"]


class ProviderFileSession(Protocol):
    async def upload(self, data: bytes, *, filename: str, mime_type: str, expires_in: int) -> ProviderCopyReceipt: ...

    async def discard(self, file_id: str) -> bool: ...

    async def holds(self, file_id: str) -> bool:
        """False only when the provider says it does not, so a lookup that fails for any other
        reason leaves a recorded copy in use.
        """
        ...

    async def filename_of(self, file_id: str) -> str | None: ...

    def read(self, file: ProviderFile, *, budget_bytes: int) -> AsyncGenerator[bytes, None]: ...

    async def aclose(self) -> None: ...


class ProviderFilePort(Protocol):
    def serves(self, provider: LLMProvider) -> bool: ...

    def open_session(
        self, *, provider: LLMProvider, instance: str, credential: ResolvedCredential
    ) -> ProviderFileSession: ...

    async def upload_attachment(
        self, *, provider: LLMProvider, credential: ResolvedCredential, data: bytes, filename: str, mime_type: str
    ) -> str:
        """For providers that cap inline bytes (Gemini); returns once the provider can read it, and
        the provider expires it on its own schedule.
        """
        ...
