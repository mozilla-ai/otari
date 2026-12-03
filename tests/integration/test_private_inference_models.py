"""A provider served inside attested enclaves is listed as a private way to call its models.

``tinfoil`` and ``groq`` both serve gpt-oss-120b, and only ``tinfoil`` serves
Llama. The model list describes each model by an offering a plain request can
use, lists the private offerings beside it, and marks a model only private
offerings serve. The model card marks each offering, and the hosted provider
says whether it is private. Model discovery is stubbed.
"""

import uuid
from collections.abc import Iterator
from typing import Any
from urllib.parse import quote

import pytest
from any_llm.types.model import Model
from fastapi.testclient import TestClient

from gateway.api.routes import _helpers as route_helpers
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.services.model_discovery_service import ProviderDiscovery
from gateway.services.secret_box import generate_secret_key
from gateway.services.tenancy import OrganizationService

from .conftest import shared_test_config

_MODELS = {
    "tinfoil": ["gpt-oss-120b", "llama3-3-70b"],
    "groq": ["openai/gpt-oss-120b"],
}
_RATES = {
    "tinfoil:gpt-oss-120b": 0.1,
    "tinfoil:llama3-3-70b": 0.2,
    "tinfoil-eu:gpt-oss-120b": 0.1,
    "tinfoil-eu:llama3-3-70b": 0.2,
    "groq:openai/gpt-oss-120b": 0.5,
}
_RELAY = f"{API_ROOT}/tinfoil/"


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
    async def _stub(impl_name: str, **_: object) -> ProviderDiscovery:
        return ProviderDiscovery(
            provider=impl_name,
            models=[Model(id=model, object="model", created=0, owned_by=impl_name) for model in _MODELS[impl_name]],
        )

    monkeypatch.setattr("gateway.services.providers._hosted_provider_service.test_provider_credentials", _stub)


def _setup(client: TestClient, headers: dict[str, str], providers: dict[str, str]) -> None:
    """``providers`` maps each hosted provider's name to its implementation."""
    for key, rate in _RATES.items():
        if key.partition(":")[0] not in providers:
            continue
        priced = client.post(
            f"{API_ROOT}/pricing",
            json={"model_key": key, "input_price_per_million": rate, "output_price_per_million": rate},
            headers=headers,
        )
        assert priced.status_code == 200, priced.text
    for name, implementation in providers.items():
        created = client.post(
            f"{API_ROOT}/hosted-providers",
            json={"provider": implementation, "name": name, "api_key": f"{name}-key"},
            headers=headers,
        )
        assert created.status_code == 201, created.text


def _listing(client: TestClient, headers: dict[str, str]) -> dict[str, dict[str, Any]]:
    response = client.get(f"{API_ROOT}/models", headers=headers)
    assert response.status_code == 200, response.text
    return {model["id"]: model for model in response.json()["data"]}


def test_a_model_lists_its_private_offerings_beside_the_one_a_plain_request_uses(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    _setup(client, master_key_header, {"tinfoil": "tinfoil", "groq": "groq"})

    models = _listing(client, master_key_header)

    shared = models["openai/gpt-oss-120b"]
    # Described by the offering a plain request reaches, though Tinfoil's is cheaper.
    assert shared["pricing"]["input_price_per_million"] == 0.5
    assert "private_only" not in shared
    [private] = shared["private_inference"]
    assert {key: private[key] for key in ("selector", "provider", "protocol", "relay", "model")} == {
        "selector": "tinfoil:gpt-oss-120b",
        "provider": "tinfoil",
        "protocol": "ehbp",
        "relay": _RELAY,
        "model": "gpt-oss-120b",
    }
    assert private["pricing"]["input_price_per_million"] == 0.1

    only_private = models["meta/llama3-3-70b"]
    assert only_private["private_only"] is True
    assert [offering["selector"] for offering in only_private["private_inference"]] == ["tinfoil:llama3-3-70b"]


def test_the_model_card_marks_each_private_offering(client: TestClient, master_key_header: dict[str, str]) -> None:
    _setup(client, master_key_header, {"tinfoil": "tinfoil", "groq": "groq"})

    response = client.get(
        f"{API_ROOT}/catalog/models/{quote('openai/gpt-oss-120b', safe='')}", headers=master_key_header
    )

    assert response.status_code == 200, response.text
    marked = {offering["selector"]: offering.get("private_inference") for offering in response.json()["offerings"]}
    assert marked["groq:openai/gpt-oss-120b"] is None
    assert marked["tinfoil:gpt-oss-120b"] == {
        "provider": "tinfoil",
        "protocol": "ehbp",
        "relay": _RELAY,
        "model": "gpt-oss-120b",
    }


def test_the_hosted_provider_says_it_is_private(client: TestClient, master_key_header: dict[str, str]) -> None:
    _setup(client, master_key_header, {"tinfoil": "tinfoil", "groq": "groq"})

    listed = client.get(f"{API_ROOT}/hosted-providers", headers=master_key_header).json()
    providers = listed if isinstance(listed, list) else listed["data"]

    assert {provider["name"]: provider["private_inference"] for provider in providers} == {
        "tinfoil": True,
        "groq": False,
    }


def test_nothing_private_is_listed_where_the_organization_does_not_allow_it(
    client: TestClient, master_key_header: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def refused(self: OrganizationService, **_: object) -> str:
        return "Private inference is off for this organization"

    monkeypatch.setattr(OrganizationService, "private_inference_refusal", refused)
    _setup(client, master_key_header, {"tinfoil": "tinfoil", "groq": "groq"})

    models = _listing(client, master_key_header)
    card = client.get(f"{API_ROOT}/catalog/models/{quote('openai/gpt-oss-120b', safe='')}", headers=master_key_header)

    assert "private_inference" not in models["openai/gpt-oss-120b"]
    assert "meta/llama3-3-70b" not in models
    assert [offering["selector"] for offering in card.json()["offerings"]] == ["groq:openai/gpt-oss-120b"]


def test_a_private_provider_its_relay_does_not_serve_is_listed_nowhere(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    _setup(client, master_key_header, {"tinfoil-eu": "tinfoil", "groq": "groq"})

    models = _listing(client, master_key_header)
    card = client.get(f"{API_ROOT}/catalog/models/{quote('openai/gpt-oss-120b', safe='')}", headers=master_key_header)

    assert "private_inference" not in models["openai/gpt-oss-120b"]
    assert "meta/llama3-3-70b" not in models
    assert [offering["selector"] for offering in card.json()["offerings"]] == ["groq:openai/gpt-oss-120b"]


def test_a_key_is_judged_by_its_own_workspace_whatever_the_query_names(
    client: TestClient, master_key_header: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    allowed = uuid.uuid4()

    async def only_the_other_workspace(
        self: OrganizationService, *, workspace_id: uuid.UUID, **_: object
    ) -> str | None:
        return None if workspace_id == allowed else "Private inference is off for this organization"

    async def any_workspace_has_an_organization(_db: object, _workspace_id: uuid.UUID) -> uuid.UUID:
        return uuid.uuid4()

    monkeypatch.setattr(OrganizationService, "private_inference_refusal", only_the_other_workspace)
    # So the other workspace is judged on its policy alone, as one in another organization would be.
    monkeypatch.setattr(route_helpers, "organization_for_workspace_id", any_workspace_has_an_organization)
    _setup(client, master_key_header, {"tinfoil": "tinfoil", "groq": "groq"})
    created = client.post(f"{API_ROOT}/keys", json={"key_name": "member"}, headers=master_key_header)
    assert created.status_code == 200, created.text
    key = {"Authorization": f"Bearer {created.json()['key']}"}

    response = client.get(f"{API_ROOT}/models", params={"workspace_id": str(allowed)}, headers=key)

    assert response.status_code == 200, response.text
    models = {model["id"]: model for model in response.json()["data"]}
    assert "private_inference" not in models["openai/gpt-oss-120b"]
    assert "meta/llama3-3-70b" not in models
