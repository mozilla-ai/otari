"""The standalone address policy leaves sign-up unrestricted."""

import pytest

from gateway.adapters.signup_address_adapter import NullSignupAddressAdapter
from gateway.container import build_container
from gateway.ports.signup_address_port import SignupAddressPort


@pytest.mark.asyncio
@pytest.mark.parametrize("address", ["ada@example.com", "ada@disposable.example"])
async def test_null_adapter_allows_every_address(address: str) -> None:
    assert await NullSignupAddressAdapter().allows_address(address)


@pytest.mark.asyncio
async def test_core_binds_an_allowing_policy() -> None:
    adapter = build_container().resolve(SignupAddressPort, None)
    assert isinstance(adapter, NullSignupAddressAdapter)
    assert await adapter.allows_address("ada@example.com")
