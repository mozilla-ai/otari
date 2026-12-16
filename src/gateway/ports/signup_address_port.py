from typing import Protocol


class SignupAddressPort(Protocol):
    async def allows_address(self, address: str) -> bool: ...
