import uuid
from typing import Protocol


class SelfServiceKeyDeactivationListener(Protocol):
    async def deactivate_self_service_keys(self, user_id: uuid.UUID) -> None: ...
