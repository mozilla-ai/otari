"""Whether files are still served, for another domain that keeps what it derived from them."""

import uuid
from collections.abc import Collection

from gateway.repositories.files import FileRepositories


class LiveFiles:
    """Answers which files the Files API still serves, read in the caller's open Unit of Work block."""

    def __init__(self, repositories: FileRepositories) -> None:
        self._files = repositories.files

    async def live_among(self, file_ids: Collection[str], *, workspace_id: uuid.UUID) -> set[str]:
        """The IDs among ``file_ids`` that name a file of the workspace neither deleted nor expired, whoever owns it."""
        return await self._files.live_ids(file_ids, workspace_id=workspace_id)
