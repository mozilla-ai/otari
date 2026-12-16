import uuid

from gateway.repositories.organizations import BootstrapMarkerRepository


class BootstrapOperatorMarker:
    def __init__(self, marker: BootstrapMarkerRepository) -> None:
        self._marker = marker

    async def user_id(self) -> uuid.UUID | None:
        return await self._marker.user_id()

    async def move(self, *, from_user_id: uuid.UUID, to_user_id: uuid.UUID) -> bool:
        return await self._marker.move(from_user_id=from_user_id, to_user_id=to_user_id)
