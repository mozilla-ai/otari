"""Authenticating is not behind the port; the port decides only which account an unlinked identity
signs in as.
"""

from dataclasses import dataclass
from typing import Protocol

from gateway.models.identity import ProviderIdentity
from gateway.models.tenancy import User


@dataclass(frozen=True, slots=True)
class IdentityResolution:
    """``new_account`` is true when this sign-in created the account or is the first way in to an
    unclaimed one.
    """

    identity: User
    new_account: bool
    password_removed: bool = False


class IdentityProviderPort(Protocol):
    async def resolve(self, external: ProviderIdentity) -> IdentityResolution:
        """Return an account only if this identity may sign in as it from then on, never pick one by
        an email claim a tenant can set.
        """
        ...


__all__ = ["IdentityProviderPort", "IdentityResolution"]
