"""A price set or read through ``/pricing`` carries ``rates``, the cost block it is."""

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import pytest
from fastapi import status
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from gateway.core.config import API_ROOT
from gateway.core.metered_pricing import billable_usage
from gateway.models.pricing import API_ORIGIN, ModelPricing
from gateway.services.pricing import price_usage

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


_LONG_INPUT = {"price": 4, "unit": "token", "overrides": [{"when": {"context": {"lt": 100_000}}, "price": 1}]}


@pytest.mark.parametrize("operator", ["lt", "lte"])
def test_a_rule_up_to_a_context_size_survives_a_reset_of_the_same_version(
    client: TestClient, master_key_header: Headers, operator: str
) -> None:
    """The columns hold only a tier, which starts at a size, so a rule up to one is not theirs to rewrite."""
    rule = {"when": {"context": {operator: 100_000}}, "price": 1}
    first = _set(
        client,
        master_key_header,
        effective_at="2026-01-01T00:00:00Z",
        rates={"text": {"input": {"price": 3, "overrides": [rule]}, "output": {"price": 15}}},
    )
    assert first.status_code == status.HTTP_200_OK, first.text

    again = _set(
        client,
        master_key_header,
        effective_at="2026-01-01T00:00:00Z",
        input_price_per_million=3,
        output_price_per_million=15,
    )

    assert again.status_code == status.HTTP_200_OK, again.text
    assert again.json()["rates"]["text"]["input"]["overrides"] == [rule]
    assert again.json()["pricing_tiers"] == []


def test_a_reset_keeps_the_rule_up_to_a_context_size_and_bills_it(
    client: TestClient, master_key_header: Headers
) -> None:
    """Reset as columns, a version an operator set keeps its rule and still bills it.

    50,000 input tokens and 1,000 output cost 0.065, not the row's 0.165: a
    version the API set again is the operator's, so the rule is kept.
    """
    first = _set(
        client,
        master_key_header,
        effective_at="2026-01-01T00:00:00Z",
        rates={"text": {"input": _LONG_INPUT, "output": {"price": 15}}},
    )
    assert first.status_code == status.HTTP_200_OK, first.text

    reset = _set(
        client,
        master_key_header,
        effective_at="2026-01-01T00:00:00Z",
        input_price_per_million=3,
        output_price_per_million=15,
    )

    assert reset.status_code == status.HTTP_200_OK, reset.text
    assert reset.json()["rates"]["text"]["input"]["overrides"] == _LONG_INPUT["overrides"]
    row = reset.json()
    stored = ModelPricing(
        model_key=row["model_key"],
        input_price_per_million=Decimal(str(row["input_price_per_million"])),
        output_price_per_million=Decimal(str(row["output_price_per_million"])),
        rates=row["rates"],
    )
    tokens = billable_usage(input_tokens=50_000, output_tokens=1_000, cache_tokens_included=True)
    charge = price_usage(stored, tokens=tokens, units={})
    assert charge is not None and charge.cost == Decimal("0.065")


_AT = datetime(2026, 1, 1, tzinfo=UTC)


def _stored(db: Session, model_key: str, **given: Any) -> None:
    """A row written straight to the table: ``POST /pricing`` stores a model under one spelling."""
    db.add(
        ModelPricing(
            model_key=model_key,
            input_price_per_million=Decimal(3),
            output_price_per_million=Decimal(15),
            unit="token",
            origin=API_ORIGIN,
            **{"effective_at": _AT, "kind": "model", **given},
        )
    )
    db.commit()


def _rows(db: Session) -> list[tuple[str, datetime]]:
    db.expire_all()
    return [
        (row.model_key, row.effective_at)
        for row in db.query(ModelPricing).order_by(ModelPricing.model_key, ModelPricing.effective_at)
    ]


def _delete(client: TestClient, headers: Headers, model_key: str, **params: Any) -> Any:
    return client.delete(f"{_ENDPOINT}/{model_key}", headers=headers, params=params)


def test_deleting_the_old_spelling_deletes_its_rows_alone(
    client: TestClient, master_key_header: Headers, db_session: Session
) -> None:
    """A model stored under both spellings loses the older rows only, when the old spelling is named."""
    _stored(db_session, "openai:gpt-4o")
    _stored(db_session, "openai/gpt-4o")

    response = _delete(client, master_key_header, "openai/gpt-4o")

    assert response.status_code == status.HTTP_204_NO_CONTENT, response.text
    assert _rows(db_session) == [("openai:gpt-4o", _AT)]


def test_deleting_with_the_current_spelling_deletes_the_old_rows_too(
    client: TestClient, master_key_header: Headers, db_session: Session
) -> None:
    _stored(db_session, "openai:gpt-4o")
    _stored(db_session, "openai/gpt-4o")

    response = _delete(client, master_key_header, "openai:gpt-4o")

    assert response.status_code == status.HTTP_204_NO_CONTENT, response.text
    assert _rows(db_session) == []


def test_the_old_spelling_with_no_rows_of_its_own_still_deletes_the_current_ones(
    client: TestClient, master_key_header: Headers, db_session: Session
) -> None:
    """A lookup falls through from the old spelling to the current one, so a delete reaches it too."""
    _stored(db_session, "openai:gpt-4o")

    response = _delete(client, master_key_header, "openai/gpt-4o")

    assert response.status_code == status.HTTP_204_NO_CONTENT, response.text
    assert _rows(db_session) == []


@pytest.mark.parametrize("named", ["openai:gpt-4o", "openai/gpt-4o"])
def test_deleting_one_version_of_the_old_spelling_deletes_only_that_version(
    client: TestClient, master_key_header: Headers, db_session: Session, named: str
) -> None:
    later = datetime(2026, 2, 1, tzinfo=UTC)
    _stored(db_session, "openai:gpt-4o")
    _stored(db_session, "openai/gpt-4o")
    _stored(db_session, "openai/gpt-4o", effective_at=later)

    response = _delete(client, master_key_header, named, effective_at="2026-02-01T00:00:00Z")

    assert response.status_code == status.HTTP_204_NO_CONTENT, response.text
    assert _rows(db_session) == [("openai/gpt-4o", _AT), ("openai:gpt-4o", _AT)]


def test_the_old_spelling_at_a_time_it_has_no_row_still_deletes_the_current_one(
    client: TestClient, master_key_header: Headers, db_session: Session
) -> None:
    _stored(db_session, "openai:gpt-4o", effective_at=datetime(2026, 2, 1, tzinfo=UTC))

    response = _delete(client, master_key_header, "openai/gpt-4o", effective_at="2026-02-01T00:00:00Z")

    assert response.status_code == status.HTTP_204_NO_CONTENT, response.text
    assert _rows(db_session) == []


def test_deleting_an_instance_reaches_every_spelling_of_its_key(
    client: TestClient, master_key_header: Headers, db_session: Session
) -> None:
    """A key naming an instance is the key of the row, so a delete takes the instance's rows as before."""
    _stored(db_session, "exa", kind="search")

    response = _delete(client, master_key_header, "exa", kind="search")

    assert response.status_code == status.HTTP_204_NO_CONTENT, response.text
    assert _rows(db_session) == []
