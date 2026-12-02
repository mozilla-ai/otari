"""A hosted model its provider stops listing is flagged, and the flag clears when it is listed again.

The provider's listing is stubbed at the dial, so each test says what the
provider lists before each refresh.
"""

from collections.abc import Iterator
from typing import Any

import pytest
from any_llm.types.model import Model
from fastapi.testclient import TestClient

from gateway.core.config import API_ROOT
from gateway.services.model_discovery_service import ProviderDiscovery
from gateway.services.secret_box import generate_secret_key

PATH = f"{API_ROOT}/hosted-providers"
MODELS = ("gpt-4o", "retired")


@pytest.fixture(autouse=True)
def _secret_key(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    yield


def _lists(monkeypatch: pytest.MonkeyPatch, *models: str, error: str | None = None) -> None:
    async def _stub(impl_name: str, **_: object) -> ProviderDiscovery:
        return ProviderDiscovery(
            provider=impl_name,
            models=[Model(id=m, object="model", created=0, owned_by=impl_name) for m in models],
            error=error,
        )

    monkeypatch.setattr("gateway.services.providers._hosted_provider_service.test_provider_credentials", _stub)


@pytest.fixture
def hosted(client: TestClient, master_key_header: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """A hosted OpenAI serving ``gpt-4o`` and ``retired``, both priced."""
    for model in MODELS:
        response = client.post(
            f"{API_ROOT}/pricing",
            json={"model_key": f"openai:{model}", "input_price_per_million": 1, "output_price_per_million": 1},
            headers=master_key_header,
        )
        assert response.status_code == 200, response.text
    _lists(monkeypatch, *MODELS)
    response = client.post(PATH, json={"provider": "openai", "api_key": "sk-x"}, headers=master_key_header)
    assert response.status_code == 201, response.text
    return master_key_header


def _refresh(client: TestClient, headers: dict[str, str]) -> dict[str, Any]:
    response = client.post(f"{PATH}/openai/models/refresh", headers=headers)
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    return body


def _listing(client: TestClient, headers: dict[str, str], **params: Any) -> dict[str, Any]:
    response = client.get(f"{PATH}/openai/models", params=params, headers=headers)
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    return body


def _row(client: TestClient, headers: dict[str, str], model: str) -> dict[str, Any]:
    return next(row for row in _listing(client, headers)["data"] if row["model"] == model)


def test_a_refresh_flags_a_model_the_provider_no_longer_lists_and_keeps_serving_it(
    client: TestClient, hosted: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _lists(monkeypatch, "gpt-4o")

    refreshed = _refresh(client, hosted)

    assert refreshed["delisted"] == ["retired"]
    retired = _row(client, hosted, "retired")
    assert retired["delisted_since"] is not None
    assert (retired["enabled"], retired["disabled_reason"]) == (True, None)
    assert _row(client, hosted, "gpt-4o")["delisted_since"] is None


def test_the_flag_keeps_the_time_of_the_first_miss(
    client: TestClient, hosted: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _lists(monkeypatch, "gpt-4o")
    _refresh(client, hosted)
    first = _row(client, hosted, "retired")["delisted_since"]

    _refresh(client, hosted)

    assert _row(client, hosted, "retired")["delisted_since"] == first


def test_the_vendor_counts_and_the_filter_name_the_delisted_models(
    client: TestClient, hosted: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _lists(monkeypatch, "gpt-4o")
    _refresh(client, hosted)

    assert sum(vendor["delisted"] for vendor in _listing(client, hosted)["vendors"]) == 1
    assert [row["model"] for row in _listing(client, hosted, delisted=True)["data"]] == ["retired"]
    assert [row["model"] for row in _listing(client, hosted, delisted=False)["data"]] == ["gpt-4o"]


def test_a_model_listed_again_loses_the_flag(
    client: TestClient, hosted: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _lists(monkeypatch, "gpt-4o")
    _refresh(client, hosted)
    _lists(monkeypatch, *MODELS)

    refreshed = _refresh(client, hosted)

    assert refreshed["delisted"] == []
    assert _row(client, hosted, "retired")["delisted_since"] is None


@pytest.mark.parametrize("error", ["upstream said no", None], ids=["failed", "empty"])
def test_a_failed_or_empty_listing_flags_nothing(
    client: TestClient, hosted: dict[str, str], monkeypatch: pytest.MonkeyPatch, error: str | None
) -> None:
    _lists(monkeypatch, error=error)

    refreshed = _refresh(client, hosted)

    assert refreshed["delisted"] == []
    assert all(row["delisted_since"] is None for row in _listing(client, hosted)["data"])


def test_a_provider_that_serves_unlisted_models_flags_nothing(
    client: TestClient, hosted: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    response = client.patch(f"{PATH}/openai", json={"serves_unlisted_models": True}, headers=hosted)
    assert response.status_code == 200, response.text
    _lists(monkeypatch, "gpt-4o")

    refreshed = _refresh(client, hosted)

    assert refreshed["delisted"] == []
    assert _row(client, hosted, "retired")["delisted_since"] is None


def test_the_catalog_update_flags_a_delisted_model_too(
    client: TestClient, hosted: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _lists(monkeypatch, "gpt-4o")

    response = client.post(f"{PATH}/catalog-update", json={}, headers=hosted)

    assert response.status_code == 200, response.text
    assert [(p["provider"], p["delisted"]) for p in response.json()["catalog"]["providers"]] == [
        ("openai", ["retired"])
    ]
    assert _row(client, hosted, "retired")["delisted_since"] is not None


def _miss(client: TestClient, headers: dict[str, str], times: int) -> dict[str, Any]:
    """Refresh ``times`` times, and answer what the last one did."""
    refreshed: dict[str, Any] = {}
    for _ in range(times):
        refreshed = _refresh(client, headers)
    return refreshed


def test_a_model_missing_from_three_listings_in_a_row_is_switched_off_as_delisted(
    client: TestClient, hosted: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _lists(monkeypatch, "gpt-4o")

    assert _miss(client, hosted, 2)["switched_off"] == []
    assert _row(client, hosted, "retired")["enabled"] is True
    assert _refresh(client, hosted)["switched_off"] == ["retired"]

    retired = _row(client, hosted, "retired")
    assert (retired["enabled"], retired["disabled_reason"]) == (False, "delisted")
    assert retired["input_price_per_million"] == 1
    assert _row(client, hosted, "gpt-4o")["enabled"] is True


def test_a_failed_listing_is_not_a_miss_and_does_not_break_the_run(
    client: TestClient, hosted: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _lists(monkeypatch, "gpt-4o")
    _miss(client, hosted, 2)
    _lists(monkeypatch, error="upstream said no")
    _refresh(client, hosted)
    assert _row(client, hosted, "retired")["enabled"] is True

    _lists(monkeypatch, "gpt-4o")

    assert _refresh(client, hosted)["switched_off"] == ["retired"]


def test_a_listing_that_names_the_model_starts_the_count_again(
    client: TestClient, hosted: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _lists(monkeypatch, "gpt-4o")
    _miss(client, hosted, 2)
    _lists(monkeypatch, *MODELS)
    _refresh(client, hosted)
    _lists(monkeypatch, "gpt-4o")

    assert _miss(client, hosted, 2)["switched_off"] == []
    assert _row(client, hosted, "retired")["enabled"] is True


def test_a_model_switched_off_as_delisted_is_served_again_once_listed(
    client: TestClient, hosted: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _lists(monkeypatch, "gpt-4o")
    _miss(client, hosted, 3)
    _lists(monkeypatch, *MODELS)

    _refresh(client, hosted)

    retired = _row(client, hosted, "retired")
    assert (retired["enabled"], retired["disabled_reason"], retired["delisted_since"]) == (True, None, None)


def test_a_model_an_operator_switched_off_stays_off_once_listed_again(
    client: TestClient, hosted: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    row = _row(client, hosted, "retired")
    assert client.patch(f"{PATH}/openai/models/{row['id']}", json={"enabled": False}, headers=hosted).status_code == 200
    _lists(monkeypatch, "gpt-4o")
    _miss(client, hosted, 3)
    assert _row(client, hosted, "retired")["disabled_reason"] == "operator"
    _lists(monkeypatch, *MODELS)

    _refresh(client, hosted)

    retired = _row(client, hosted, "retired")
    assert (retired["enabled"], retired["disabled_reason"]) == (False, "operator")


def test_an_operator_switches_a_delisted_model_back_on_and_a_refresh_leaves_it_on(
    client: TestClient, hosted: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _lists(monkeypatch, "gpt-4o")
    _miss(client, hosted, 3)
    row = _row(client, hosted, "retired")
    assert client.patch(f"{PATH}/openai/models/{row['id']}", json={"enabled": True}, headers=hosted).status_code == 200

    assert _miss(client, hosted, 3)["switched_off"] == []

    retired = _row(client, hosted, "retired")
    assert (retired["enabled"], retired["disabled_reason"]) == (True, None)
    assert retired["delisted_since"] is not None


def test_a_vendor_wide_switch_on_leaves_a_delisted_model_off(
    client: TestClient, hosted: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _lists(monkeypatch, "gpt-4o")
    _miss(client, hosted, 3)
    vendor = _row(client, hosted, "retired")["vendor"]

    response = client.post(f"{PATH}/openai/models/switch", json={"vendor": vendor, "enabled": True}, headers=hosted)

    assert response.status_code == 200, response.text
    assert response.json()["skipped_delisted"] == 1
    assert _row(client, hosted, "retired")["enabled"] is False


def test_a_vendor_wide_switch_on_leaves_off_a_flagged_model_an_operator_switched_off(
    client: TestClient, hosted: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    row = _row(client, hosted, "retired")
    assert client.patch(f"{PATH}/openai/models/{row['id']}", json={"enabled": False}, headers=hosted).status_code == 200
    _lists(monkeypatch, "gpt-4o")
    _miss(client, hosted, 1)

    response = client.post(
        f"{PATH}/openai/models/switch", json={"vendor": row["vendor"], "enabled": True}, headers=hosted
    )

    assert response.status_code == 200, response.text
    assert response.json()["skipped_delisted"] == 1
    assert _row(client, hosted, "retired")["enabled"] is False


def test_an_unpriced_model_missing_from_three_listings_stays_off_once_it_is_priced(
    client: TestClient, hosted: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _lists(monkeypatch, *MODELS, "no-price-yet")
    _refresh(client, hosted)
    assert _row(client, hosted, "no-price-yet")["disabled_reason"] == "unpriced"
    _lists(monkeypatch, *MODELS)

    assert _miss(client, hosted, 3)["switched_off"] == []

    assert _row(client, hosted, "no-price-yet")["disabled_reason"] == "delisted"
    response = client.post(
        f"{API_ROOT}/pricing",
        json={"model_key": "openai:no-price-yet", "input_price_per_million": 1, "output_price_per_million": 1},
        headers=hosted,
    )
    assert response.status_code == 200, response.text
    _refresh(client, hosted)
    priced = _row(client, hosted, "no-price-yet")
    assert (priced["enabled"], priced["disabled_reason"]) == (False, "delisted")


def test_removing_the_delisted_models_takes_them_off_the_roster_and_keeps_the_rest(
    client: TestClient, hosted: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _lists(monkeypatch, "gpt-4o")
    _refresh(client, hosted)

    response = client.post(f"{PATH}/openai/models/remove-delisted", json={}, headers=hosted)

    assert response.status_code == 200, response.text
    assert response.json() == {"removed": ["retired"]}
    assert [row["model"] for row in _listing(client, hosted)["data"]] == ["gpt-4o"]
    prices = client.get(f"{API_ROOT}/pricing", headers=hosted).json()
    assert "openai:retired" in str(prices)


def test_removing_the_delisted_models_of_one_vendor_leaves_the_other_vendors_alone(
    client: TestClient, hosted: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _lists(monkeypatch, "gpt-4o")
    _refresh(client, hosted)

    response = client.post(f"{PATH}/openai/models/remove-delisted", json={"vendor": "Nobody"}, headers=hosted)

    assert response.status_code == 200, response.text
    assert response.json() == {"removed": []}
    assert len(_listing(client, hosted)["data"]) == 2


def test_removing_the_delisted_models_of_a_provider_that_does_not_exist_is_a_404(
    client: TestClient, hosted: dict[str, str]
) -> None:
    response = client.post(f"{PATH}/nowhere/models/remove-delisted", json={}, headers=hosted)

    assert response.status_code == 404
