"""Whether an email address is acceptable for sign-up."""

from typing import Protocol


class SignupAddressPort(Protocol):
    """An address-only policy, independent of whether an account already exists."""

    async def allows_address(self, address: str) -> bool:
        """Accept or refuse a validated address before any identity or invitation lookup."""
        ...
