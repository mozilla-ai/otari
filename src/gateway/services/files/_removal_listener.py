from collections.abc import Collection
from typing import Protocol


class FileRemovalListener(Protocol):
    """Told of files the Files API stops serving: deleted, expired, or released with their owner's account.

    Runs inside the caller's Unit of Work, which it never commits. Told of a file more than once, as the sweep
    reclaims one already deleted, it has nothing left to do.
    """

    async def files_gone(self, file_ids: Collection[str]) -> None: ...
