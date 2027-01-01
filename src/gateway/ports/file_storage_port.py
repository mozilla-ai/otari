"""Adapters use ``asyncio.to_thread``, not AnyIO, because ``delete`` runs during cancellation and an
AnyIO checkpoint in a cancelled scope raises first.
"""

from collections.abc import AsyncGenerator, AsyncIterator
from typing import Protocol

__all__ = ["FILE_STORE_ERRORS", "FileStoragePort"]

FILE_STORE_ERRORS: tuple[type[Exception], ...] = (OSError, ValueError)


class FileStoragePort(Protocol):
    async def allocate(self, file_id: str) -> str:
        """An implementation must create nothing in the store here, because a ref can be minted for
        a write that never happens.
        """
        ...

    async def put(self, storage_ref: str, data: bytes) -> None: ...

    async def get(self, storage_ref: str) -> bytes: ...

    async def put_stream(self, storage_ref: str, chunks: AsyncIterator[bytes]) -> int:
        """No size ceiling of its own (the producer of ``chunks`` caps it); cleanup of a failed or
        abandoned stream is best effort, so bytes may remain at ``storage_ref``.
        """
        ...

    def get_stream(self, storage_ref: str) -> AsyncGenerator[bytes, None]:
        """Not ``async`` because calling an async-generator function returns the generator, not an
        awaitable; ``AsyncGenerator`` so the stream can be closed early with ``aclose()``.
        """
        ...

    async def delete(self, storage_ref: str) -> None: ...

    async def aclose(self) -> None:
        """Release any client the store holds. Every implementation, an overlay's included, must
        define this, as a no-op if it holds none. Called once at shutdown, after the last use.
        """
        ...
