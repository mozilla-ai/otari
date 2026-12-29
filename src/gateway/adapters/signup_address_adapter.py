"""The core sign-up address policy imposes no additional restrictions."""

from gateway.ports.signup_address_port import SignupAddressPort


class NullSignupAddressAdapter(SignupAddressPort):
    """Allow every validated address."""

    async def allows_address(self, address: str) -> bool:
        return True
