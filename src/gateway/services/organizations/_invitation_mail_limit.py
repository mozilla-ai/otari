import hashlib
import uuid

from gateway.core.settings.organizations import INVITATION_MAIL_WINDOW_HOURS
from gateway.ports.rate_limit_store_port import RateLimitStorePort

_WINDOW_SEC = INVITATION_MAIL_WINDOW_HOURS * 3600.0


class InvitationMailLimit:
    """An invitation email carries organization-chosen text from the deployment's own sender, so
    without a per-address limit it would be an open relay.
    """

    def __init__(
        self, store: RateLimitStorePort | None, *, per_organization: int | None, per_address: int | None
    ) -> None:
        self._store = store
        self._per_organization = per_organization
        self._per_address = per_address

    async def admit(self, organization_id: uuid.UUID, address: str) -> bool:
        """A refusal counts nothing against either limit."""
        if self._store is None:
            return True
        # Hashed, so the store never holds an address in the clear.
        address_key = f"invitation-mail:to:{hashlib.sha256(address.encode()).hexdigest()}"
        address_hit = None
        if self._per_address is not None:
            address_hit = await self._store.hit(address_key, self._per_address, _WINDOW_SEC)
            if not address_hit.allowed:
                return False
        if self._per_organization is not None:
            organization_hit = await self._store.hit(
                f"invitation-mail:org:{organization_id}", self._per_organization, _WINDOW_SEC
            )
            if not organization_hit.allowed:
                if address_hit is not None and address_hit.handle is not None:
                    await self._store.settle(address_key, address_hit.handle, 0)
                return False
        return True
