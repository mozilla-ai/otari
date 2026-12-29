from collections.abc import Collection
from typing import Protocol


class BlockedAddresses(Protocol):
    """An implementation reads through the request's Unit of Work, so call it before staging any
    write or inside an open block.
    """

    async def blocked_among(self, emails: Collection[str]) -> set[str]: ...
