import uuid
from datetime import datetime

from gateway.core.addresses import normalized_address
from gateway.core.email_domains import email_domain
from gateway.services.organizations._blocked_addresses import BlockedAddresses
from gateway.services.organizations._claimed_domains import ClaimedDomains


class DeliveryRule:
    def __init__(self, domains: ClaimedDomains, blocked: BlockedAddresses) -> None:
        self._domains = domains
        self._blocked = blocked

    async def allows(self, email: str, organization_id: uuid.UUID, *, now: datetime) -> bool:
        """Callers must call this inside an open Unit of Work block."""
        address = normalized_address(email)
        if address is None:
            return False
        domain = email_domain(address)
        if domain is None or await self._blocked.blocked_among([address]):
            return False
        proof = await self._domains.get_verified_by_domain(domain)
        return proof is None or proof.organization_id == organization_id or proof.proof_expired(now=now)
