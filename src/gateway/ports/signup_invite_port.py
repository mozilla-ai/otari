from typing import Protocol


class SignupInvitePort(Protocol):
    """One implementation answers for the whole deployment; binding replaces rather than adds."""

    async def allows_an_account(self, token: str, *, claimed_address: str) -> bool:
        """True only for a link this deployment sent to the claimed address; a false proof exposes
        the account to any organization proving the domain.
        """
        ...
