"""``GET /models?free_tier=true`` narrows the listing to what the billing port says free credit pays for.

A probe overlay binds a billing port that covers one offering, so the listing is
checked end to end: the query parameter, the offerings the route asks about, and
the catalog ids it answers with. A deployment with no overlay lists nothing as
free-tier, because the core billing port covers nothing.
"""

import itertools
import sys
from collections.abc import Generator
from pathlib import Path
from types import ModuleType

import pytest
from fastapi.testclient import TestClient

from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig

from .conftest import build_test_client

MODULE = "probe_free_tier_listing"
PROBE_BOOTSTRAP = """
from gateway.adapters.billing_adapter import NullBillingAdapter
from gateway.container import Container
from gateway.ports.billing_port import BillingPort

ASKED = []


class FreeTierBilling(NullBillingAdapter):
    async def free_tier_offerings(self, offerings):
        ASKED.append(offerings)
        return frozenset(offering for offering in offerings if offering == ("freebox", "free-m"))


def register(container: Container) -> None:
    container.bind(BillingPort, FreeTierBilling)
"""
_NAMES = (f"{MODULE}_{n}" for n in itertools.count())
MASTER = {API_KEY_HEADER: "Bearer test-master-key"}


def _config(postgres_url: str, *, bootstrap: str | None = None) -> GatewayConfig:
    return GatewayConfig(
        database_url=postgres_url,
        master_key="test-master-key",
        host="127.0.0.1",
        port=8000,
        auto_migrate=False,
        require_pricing=False,
        providers={
            "freebox": {
                "provider_type": "openai",
                "api_base": "https://free.example/v1",
                "api_key": "***",
                "models": ["free-m"],
            },
            "paidbox": {
                "provider_type": "openai",
                "api_base": "https://paid.example/v1",
                "api_key": "***",
                "models": ["paid-m"],
            },
        },
        bootstrap=bootstrap,
    )


@pytest.fixture
def probed(
    postgres_url: str, clean_database: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[tuple[TestClient, ModuleType]]:
    name = next(_NAMES)
    (tmp_path / f"{name}.py").write_text(PROBE_BOOTSTRAP)
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop(name, None)
    try:
        for client in build_test_client(_config(postgres_url, bootstrap=f"{name}:register")):
            yield client, sys.modules[name]
    finally:
        sys.modules.pop(name, None)


@pytest.fixture
def unprobed(postgres_url: str, clean_database: None) -> Generator[TestClient]:
    yield from build_test_client(_config(postgres_url))


def _key_header(client: TestClient) -> dict[str, str]:
    response = client.post(f"{API_ROOT}/keys", json={"key_name": "free-tier-listing"}, headers=MASTER)
    assert response.status_code == 200, response.text
    return {API_KEY_HEADER: f"Bearer {response.json()['key']}"}


def _ids(client: TestClient, headers: dict[str, str], **params: str) -> set[str]:
    response = client.get(f"{API_ROOT}/models", headers=headers, params=params)
    assert response.status_code == 200, response.text
    return {model["id"] for model in response.json()["data"]}


def test_the_free_tier_filter_lists_what_the_port_covers(probed: tuple[TestClient, ModuleType]) -> None:
    client, probe = probed
    headers = _key_header(client)

    assert _ids(client, headers, free_tier="true") == {"free-m"}
    assert ("freebox", "free-m") in probe.ASKED[-1] and ("paidbox", "paid-m") in probe.ASKED[-1]
    assert {"free-m", "paid-m"} <= _ids(client, headers)


def test_the_listing_asks_the_port_nothing_without_the_filter(probed: tuple[TestClient, ModuleType]) -> None:
    client, probe = probed
    _ids(client, _key_header(client), free_tier="false")
    assert probe.ASKED == []


def test_a_deployment_without_free_credit_lists_no_free_tier_model(unprobed: TestClient) -> None:
    headers = _key_header(unprobed)
    assert _ids(unprobed, headers, free_tier="true") == set()
    assert {"free-m", "paid-m"} <= _ids(unprobed, headers)
