"""A hosted provider whose upstream is Tinfoil serves no request outside the relay.

Served anywhere else, the gateway would attest and encrypt on the caller's
behalf, and so read the plaintext. A catalog ID that Tinfoil and another
provider both offer goes to the other one, however cheap Tinfoil is, and a
name that is Tinfoil under another name is refused before any provider is
called. Model discovery is stubbed; the provider call is captured at the
any-llm boundary.
"""

from collections.abc import Iterator
from unittest.mock import AsyncMock, patch

import pytest
from any_llm.types.completion import ChatCompletion, ChatCompletionMessage, Choice, CompletionUsage
from any_llm.types.model import Model
from fastapi.testclient import TestClient

from gateway.core.config import API_ROOT, GatewayConfig
from gateway.services.model_discovery_service import ProviderDiscovery
from gateway.services.secret_box import generate_secret_key

from .conftest import shared_test_config


@pytest.fixture(scope="module")
def test_config(postgres_url: str) -> GatewayConfig:
    """The shared configuration declaring no provider, so nothing configured shadows a hosted one."""
    return shared_test_config(postgres_url, {})


@pytest.fixture(autouse=True)
def _environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("TINFOIL_API_KEY", raising=False)
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    yield


@pytest.fixture(autouse=True)
def _discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    ids = {"tinfoil": "gpt-oss-120b", "groq": "openai/gpt-oss-120b"}

    async def _stub(impl_name: str, **_: object) -> ProviderDiscovery:
        return ProviderDiscovery(
            provider=impl_name, models=[Model(id=ids[impl_name], object="model", created=0, owned_by=impl_name)]
        )

    monkeypatch.setattr("gateway.services.providers._hosted_provider_service.test_provider_credentials", _stub)


def _setup(client: TestClient, headers: dict[str, str], providers: dict[str, tuple[str, str, float]]) -> None:
    """``providers`` maps each hosted provider's name to its implementation, model id and input rate."""
    assert client.post(f"{API_ROOT}/users", json={"user_id": "u1", "alias": "u1"}, headers=headers).status_code == 200
    for name, (implementation, model, rate) in providers.items():
        priced = client.post(
            f"{API_ROOT}/pricing",
            json={"model_key": f"{name}:{model}", "input_price_per_million": rate, "output_price_per_million": rate},
            headers=headers,
        )
        assert priced.status_code == 200, priced.text
        created = client.post(
            f"{API_ROOT}/hosted-providers",
            json={"provider": implementation, "name": name, "api_key": f"{name}-hosted-key"},
            headers=headers,
        )
        assert created.status_code == 201, created.text


def _chat(client: TestClient, headers: dict[str, str], model: str) -> tuple[AsyncMock, int, str]:
    completion = ChatCompletion(
        id="chatcmpl-1",
        object="chat.completion",
        created=0,
        model=model,
        choices=[Choice(index=0, finish_reason="stop", message=ChatCompletionMessage(role="assistant", content="Hi"))],
        usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )
    provider_call = AsyncMock(return_value=completion)
    with patch("gateway.api.routes.chat.acompletion", new=provider_call):
        response = client.post(
            f"{API_ROOT}/chat/completions",
            json={"model": model, "messages": [{"role": "user", "content": "Hi"}], "user": "u1"},
            headers=headers,
        )
    return provider_call, response.status_code, response.text


def test_a_catalog_id_tinfoil_also_offers_is_served_by_the_other_provider(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    _setup(
        client,
        master_key_header,
        {"tinfoil": ("tinfoil", "gpt-oss-120b", 0.01), "groq": ("groq", "openai/gpt-oss-120b", 0.5)},
    )

    provider_call, status_code, text = _chat(client, master_key_header, "openai/gpt-oss-120b")

    assert status_code == 200, text
    [call] = provider_call.call_args_list
    assert call.kwargs["model"].startswith("groq:")
    assert call.kwargs["api_key"] == "groq-hosted-key"


def test_tinfoil_under_another_name_is_refused_before_any_provider_is_called(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    _setup(client, master_key_header, {"private": ("tinfoil", "gpt-oss-120b", 0.1)})

    provider_call, status_code, text = _chat(client, master_key_header, "private:gpt-oss-120b")

    assert status_code == 400, text
    provider_call.assert_not_called()
