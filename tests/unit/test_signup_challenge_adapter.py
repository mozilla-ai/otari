"""The standalone signup challenge asks for no proof."""

import pytest

from gateway.adapters.signup_challenge_adapter import NullSignupChallengeAdapter
from gateway.container import build_container
from gateway.ports.signup_challenge_port import SignupChallengePort


@pytest.mark.asyncio
@pytest.mark.parametrize("token", [None, "", "any-token"])
async def test_null_adapter_admits_every_signup(token: str | None) -> None:
    assert await NullSignupChallengeAdapter().passes(token, client_ip="203.0.113.7")


@pytest.mark.asyncio
async def test_core_binds_an_admitting_challenge() -> None:
    adapter = build_container().resolve(SignupChallengePort, None)
    assert isinstance(adapter, NullSignupChallengeAdapter)
    assert await adapter.passes(None, client_ip=None)
