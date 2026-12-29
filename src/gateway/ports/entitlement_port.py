"""Scoped per deployment, never per user; hiding a link is not authorization, so overlay routers are
gated server-side with ``require_capability``.
"""

from typing import Protocol


class EntitlementPort(Protocol):
    async def entitlements(self) -> set[str]:
        """Capability names are open-ended strings rather than an enum because an overlay ships
        capabilities the base cannot enumerate.
        """
        ...
