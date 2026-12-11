"""A provider key checked before it is stored follows no redirect, where the provider's SDK can be told so."""

from typing import Any

import httpx
import httpx2
import pytest
from any_llm.types.model import Model

from gateway.services.model_discovery_service import ProviderDiscovery
from gateway.services.providers import OrgProviderModelService
from gateway.services.providers import _org_provider_model_service as module


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "client_type"),
    [("openrouter", httpx.AsyncClient), ("openai", httpx.AsyncClient), ("anthropic", httpx2.AsyncClient)],
)
async def test_the_check_dials_through_a_client_that_follows_no_redirect(
    monkeypatch: pytest.MonkeyPatch, provider: str, client_type: type
) -> None:
    seen: list[Any] = []

    async def _listed(impl_name: str, *, client_args: dict[str, Any] | None = None, **_: object) -> ProviderDiscovery:
        seen.append((client_args or {}).get("http_client"))
        return ProviderDiscovery(provider=impl_name, models=[Model(id="m", object="model", created=0, owned_by="x")])

    monkeypatch.setattr(module, "test_provider_credentials", _listed)
    check = await OrgProviderModelService.check_credential(provider=provider, api_key="sk-test", timeout=1.0)
    assert [model.id for model in check.models] == ["m"]
    [client] = seen
    assert isinstance(client, client_type)
    assert isinstance(client, httpx.AsyncClient | httpx2.AsyncClient) and client.follow_redirects is False


@pytest.mark.asyncio
async def test_a_provider_whose_sdk_takes_no_client_is_checked_as_before(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Any] = []

    async def _listed(impl_name: str, *, client_args: dict[str, Any] | None = None, **_: object) -> ProviderDiscovery:
        seen.append(client_args)
        return ProviderDiscovery(provider=impl_name, models=[])

    monkeypatch.setattr(module, "test_provider_credentials", _listed)
    await OrgProviderModelService.check_credential(provider="gemini", api_key="k", timeout=1.0)
    assert seen == [None]
