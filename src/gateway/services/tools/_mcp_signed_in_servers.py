import uuid
from collections.abc import Collection

from gateway.repositories.tools import McpUserConnectionRepository


class McpSignedInServers:
    def __init__(self, connections: McpUserConnectionRepository) -> None:
        self._connections = connections

    async def signed_in(self, user_id: str, server_ids: Collection[uuid.UUID]) -> set[uuid.UUID]:
        return await self._connections.connected_server_ids(user_id, server_ids)


__all__ = ["McpSignedInServers"]
