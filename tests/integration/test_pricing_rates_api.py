"""A price set or read through ``/pricing`` carries ``rates``, the cost block it is."""

from typing import Any

import pytest
from fastapi import status
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from gateway.core.config import API_ROOT
from gateway.models.pricing import ModelPricing

pytestmark = pytest.mark.usefixtures("unpriced_builtin_fetch")

Headers = dict[str, str]
_ENDPOINT = f"{API_ROOT}/pricing"
_IMAGE = {"image": {"output": {"price": 0.04, "unit": "image"}}}


def _set(client: TestClient, headers: dict[str, str], **body: Any) -> Any:
    return client.post(_ENDPOINT, json={"model_key": "openai:gpt-image-1", **body}, headers=headers)


def test_a_price_given_as_rates_reads_back_with_its_columns(client: TestClient, master_key_header: Headers) -> None:
    response = _set(client, master_key_header, rates=_IMAGE)

    assert response.status_code == status.HTTP_200_OK, response.text
    row = response.json()
    assert (row["unit"], row["input_price_per_million"], row["output_price_per_million"]) == ("image", 40000.0, 0.0)
    assert row["rates"] == _IMAGE
    listed = client.get(_ENDPOINT, headers=master_key_header).json()
    assert next(item["rates"] for item in listed if item["model_key"] == "openai:gpt-image-1") == _IMAGE


def test_a_price_given_as_columns_reads_back_with_its_rates(client: TestClient, master_key_header: Headers) -> None:
    response = _set(
        client,
        master_key_header,
        input_price_per_million=3,
        output_price_per_million=15,
        cache_read_price_per_million=0.3,
    )

    assert response.status_code == status.HTTP_200_OK, response.text
    assert response.json()["rates"] == {
        "text": {
            "input": {"price": 3.0, "unit": "token", "cache": {"read": 0.3}},
            "output": {"price": 15.0, "unit": "token"},
        }
    }


def test_rates_leave_no_cache_rate_to_inherit(client: TestClient, master_key_header: Headers) -> None:
    """A later version given as a block carries the block's cache prices alone, not the earlier version's."""
    assert (
        _set(
            client,
            master_key_header,
            input_price_per_million=3,
            output_price_per_million=15,
            cache_read_price_per_million=0.3,
        ).status_code
        == status.HTTP_200_OK
    )
    later = _set(client, master_key_header, rates={"text": {"input": {"price": 5}, "output": {"price": 20}}})

    assert later.status_code == status.HTTP_200_OK, later.text
    row = later.json()
    assert (row["cache_read_price_per_million"], row["rates"]["text"]["input"].get("cache")) == (None, None)


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        (
            {"rates": _IMAGE, "input_price_per_million": 3, "output_price_per_million": 15},
            "remove input_price_per_million",
        ),
        ({"rates": _IMAGE, "unit": "image"}, "remove unit"),
        ({"rates": _IMAGE, "price_per_request": 0.01}, "remove price_per_request"),
        ({"rates": {"image": {"output": {"prize": 0.04}}}}, "prize"),
        ({"rates": {"text": {"input": {"price": 3, "unit": "tokens"}}}}, "unit"),
        ({"rates": {}}, "price nothing"),
        ({"rates": {"text": {"input": {"price": -1}}}}, "greater than or equal to 0"),
        (
            {"rates": {"text": {"input": {"price": 1, "overrides": [{"when": {"moon": {"equals": 1}}, "price": 2}]}}}},
            "when.moon is not a condition models.dev lists",
        ),
        (
            {
                "rates": {
                    "text": {"input": {"price": 1}},
                    "multipliers": [{"when": {"service_tier": {"equals": "flex", "in": ["flex"]}}, "factor": 2}],
                }
            },
            "when.service_tier is not one operator and its operand",
        ),
        (
            {
                "rates": {
                    "text": {"input": {"price": 1}},
                    "multipliers": [{"when": {"not": {"context": {"over": 5}}}, "factor": 2}],
                }
            },
            "uses over, which is not an operator models.dev lists",
        ),
    ],
)
def test_a_block_the_api_cannot_take_is_refused(
    client: TestClient, master_key_header: Headers, body: dict[str, Any], reason: str
) -> None:
    response = _set(client, master_key_header, **body)

    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT, response.text
    assert reason in response.text


@pytest.mark.parametrize(
    "rate", [pytest.param("1e309", id="infinity"), pytest.param("1e10", id="past-the-column-ceiling")]
)
def test_a_rate_the_column_cannot_hold_is_refused(client: TestClient, master_key_header: Headers, rate: str) -> None:
    """A 422 at the body, rather than a numeric overflow answered as a 500 with nothing named.

    Sent as raw JSON text: ``1e309`` is a number no float literal spells, and it is
    what a client writing an out-of-range price puts on the wire.
    """
    response = client.post(
        _ENDPOINT,
        content=(
            '{"model_key": "openai:gpt-4o", "input_price_per_million": ' + rate + ', "output_price_per_million": 0}'
        ),
        headers={**master_key_header, "Content-Type": "application/json"},
    )

    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT, response.text
    assert "input_price_per_million" in response.text


def test_a_stored_tier_above_the_bound_still_lists(
    client: TestClient, master_key_header: Headers, test_db: Session
) -> None:
    """A row written before tiers were bounded is readable, not a 500 on every listing.

    The tier goes straight into the column, since no request can write one now.
    Its rate is over the bound and must still come back as stored.
    """
    created = _set(client, master_key_header, input_price_per_million=1, output_price_per_million=2)
    assert created.status_code == status.HTTP_200_OK, created.text
    row = test_db.query(ModelPricing).filter(ModelPricing.model_key == "openai:gpt-image-1").one()
    row.pricing_tiers = [{"min_input_tokens": 1000, "input_price_per_million": 1e10}]
    test_db.commit()

    listed = client.get(_ENDPOINT, headers=master_key_header)

    assert listed.status_code == status.HTTP_200_OK, listed.text
    tiers = next(item["pricing_tiers"] for item in listed.json() if item["model_key"] == "openai:gpt-image-1")
    assert tiers[0]["min_input_tokens"] == 1000
    assert tiers[0]["input_price_per_million"] == 1e10


def test_a_search_price_given_as_rates_is_per_request(client: TestClient, master_key_header: Headers) -> None:
    response = client.post(
        _ENDPOINT,
        json={"model_key": "exa", "kind": "search", "rates": {"text": {"input": {"price": 0.005, "unit": "request"}}}},
        headers=master_key_header,
    )

    assert response.status_code == status.HTTP_200_OK, response.text
    row = response.json()
    assert (row["unit"], row["price_per_request"], row["input_price_per_million"]) == ("request", 0.005, 5000.0)


def test_rewriting_a_version_inherits_from_that_version(client: TestClient, master_key_header: Headers) -> None:
    """A later version's cache rates and tiers stay its own when an earlier one is corrected."""
    first = {"effective_at": "2020-01-01T00:00:00Z", "cache_read_price_per_million": 0.1}
    later = {
        "effective_at": "2099-01-01T00:00:00Z",
        "cache_read_price_per_million": 0.5,
        "cache_write_price_per_million": 4,
        "pricing_tiers": [{"min_input_tokens": 200_000, "input_price_per_million": 9}],
    }
    for version in (first, later):
        written = _set(client, master_key_header, input_price_per_million=3, output_price_per_million=15, **version)
        assert written.status_code == status.HTTP_200_OK, written.text

    corrected = _set(
        client,
        master_key_header,
        input_price_per_million=2,
        output_price_per_million=8,
        effective_at=first["effective_at"],
    )

    assert corrected.status_code == status.HTTP_200_OK, corrected.text
    row = corrected.json()
    kept = (row["cache_read_price_per_million"], row["cache_write_price_per_million"], row["pricing_tiers"])
    assert kept == (0.1, None, [])


def test_rates_take_a_null_for_every_optional_price(client: TestClient, master_key_header: Headers) -> None:
    cache = {"read": None, "write": None, "storage": None, "explicit": None}
    rates = {
        "text": {"input": {"price": 3, "unit": None, "reasoning": None, "cache": cache}, "output": {"price": 15}},
        "web_search": None,
    }

    response = _set(client, master_key_header, rates=rates)

    assert response.status_code == status.HTTP_200_OK, response.text
    assert response.json()["cache_write_price_per_million"] is None
