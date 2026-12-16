"""A data key's plaintext lives only in process memory; :class:`ContentKeyError` never carries key
material, wrapped keys or context values.
"""

from dataclasses import dataclass
from typing import Literal, Protocol

ContentKeyFailure = Literal["unavailable", "denied", "rejected"]


class ContentKeyError(Exception):
    """``reason`` is ``unavailable`` (source unreachable or refused for load), ``denied`` (refused
    this process) or ``rejected`` (wrapped key not opened for this context).
    """

    def __init__(self, reason: ContentKeyFailure, message: str) -> None:
        super().__init__(message)
        self.reason: ContentKeyFailure = reason


@dataclass(frozen=True, repr=False)
class DataKey:
    """Its ``repr`` names only the wrapper."""

    wrapper: str
    """Which wrapper made it, stored with the ciphertext so the same one opens it."""
    plaintext: bytes
    """32 bytes for AES-256. Never stored, logged or returned."""
    wrapped: bytes
    """What is stored beside the ciphertext."""

    def __repr__(self) -> str:
        return f"DataKey(wrapper={self.wrapper!r})"


class DataKeySource(Protocol):
    wrapper: str
    """The name stored with each key it wraps, so the same source opens it."""

    async def new_data_key(self, context: dict[str, str]) -> DataKey: ...

    async def open_data_key(self, wrapped: bytes, context: dict[str, str]) -> bytes: ...

    def close(self) -> None: ...


class ContentKeyPort(Protocol):
    @property
    def wrapper(self) -> str | None: ...

    async def new_data_key(self, context: dict[str, str]) -> DataKey: ...

    async def open_data_key(self, wrapper: str, wrapped: bytes, context: dict[str, str]) -> bytes: ...

    def close(self) -> None: ...
