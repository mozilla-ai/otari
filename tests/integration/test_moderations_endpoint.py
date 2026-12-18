"""Tests for the POST /api/v1/moderations endpoint."""

import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from gateway.core.config import API_ROOT
from gateway.models.usage import UsageLog
from gateway.services.pricing_service import (
    configure_default_pricing,
    default_model_pricing,
)
from gateway.types.moderation import ModerationResponse, ModerationResult


def _mock_moderation_response() -> ModerationResponse:
    """Build a real ModerationResponse for testing."""
    return ModerationResponse(
        id="modr-test",
        model="omni-moderation-latest",
        results=[
            ModerationResult(
                flagged=True,
                categories={"violence": True},
                category_scores={"violence": 0.93},
            )
        ],
    )


def test_moderations_requires_auth(client: TestClient) -> None:
    """POST /api/v1/moderations requires authentication."""
    resp = client.post(
        f"{API_ROOT}/moderations",
        json={"model": "openai:omni-moderation-latest", "input": "hello"},
    )
    assert resp.status_code == 401


def test_moderations_with_api_key(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    """POST /api/v1/moderations works with API key authentication."""
    mock_resp = _mock_moderation_response()
    with patch(
        "gateway.api.routes.moderations.amoderation",
        new_callable=AsyncMock,
        return_value=mock_resp,
    ):
        resp = client.post(
            f"{API_ROOT}/moderations",
            json={"model": "openai:omni-moderation-latest", "input": "hello"},
            headers=api_key_header,
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["id"] == "modr-test"
    assert len(data["results"]) == 1
    assert data["results"][0]["flagged"] is True


def test_moderations_master_key_requires_user(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """POST /api/v1/moderations with master key requires 'user' field."""
    mock_resp = _mock_moderation_response()
    with patch(
        "gateway.api.routes.moderations.amoderation",
        new_callable=AsyncMock,
        return_value=mock_resp,
    ):
        resp = client.post(
            f"{API_ROOT}/moderations",
            json={"model": "openai:omni-moderation-latest", "input": "hello"},
            headers=master_key_header,
        )
    assert resp.status_code == 400
    assert "user" in resp.json()["detail"].lower()


def test_moderations_master_key_with_user(
    client: TestClient,
    master_key_header: dict[str, str],
    test_user: dict[str, Any],
) -> None:
    """POST /api/v1/moderations with master key + user field succeeds."""
    mock_resp = _mock_moderation_response()
    with patch(
        "gateway.api.routes.moderations.amoderation",
        new_callable=AsyncMock,
        return_value=mock_resp,
    ):
        resp = client.post(
            f"{API_ROOT}/moderations",
            json={
                "model": "openai:omni-moderation-latest",
                "input": "hello",
                "user": test_user["user_id"],
            },
            headers=master_key_header,
        )
    assert resp.status_code == 200


def test_moderations_list_input(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    """POST /api/v1/moderations accepts a list of strings as input."""
    mock_resp = _mock_moderation_response()
    with patch(
        "gateway.api.routes.moderations.amoderation",
        new_callable=AsyncMock,
        return_value=mock_resp,
    ):
        resp = client.post(
            f"{API_ROOT}/moderations",
            json={
                "model": "openai:omni-moderation-latest",
                "input": ["hello", "world"],
            },
            headers=api_key_header,
        )
    assert resp.status_code == 200


def test_moderations_multimodal_input(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    """POST /api/v1/moderations accepts multimodal content-part dicts."""
    mock_resp = _mock_moderation_response()
    multimodal_input = [
        {"type": "text", "text": "describe this"},
        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
    ]
    with patch(
        "gateway.api.routes.moderations.amoderation",
        new_callable=AsyncMock,
        return_value=mock_resp,
    ) as mock:
        resp = client.post(
            f"{API_ROOT}/moderations",
            json={
                "model": "openai:omni-moderation-latest",
                "input": multimodal_input,
            },
            headers=api_key_header,
        )
    assert resp.status_code == 200
    assert mock.call_args.kwargs["input"] == multimodal_input


def test_moderations_provider_error(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    """POST /api/v1/moderations returns 502 when the provider fails."""
    with patch(
        "gateway.api.routes.moderations.amoderation",
        new_callable=AsyncMock,
        side_effect=RuntimeError("provider down"),
    ):
        resp = client.post(
            f"{API_ROOT}/moderations",
            json={"model": "openai:omni-moderation-latest", "input": "hello"},
            headers=api_key_header,
        )
    assert resp.status_code == 502
    assert "could not be completed" in resp.json()["detail"].lower()


def test_moderations_unsupported_provider_returns_400(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    """Unsupported provider (NotImplementedError) returns 400 with the locked phrasing."""
    with patch(
        "gateway.api.routes.moderations.amoderation",
        new_callable=AsyncMock,
        side_effect=NotImplementedError("Provider anthropic does not support moderation"),
    ):
        resp = client.post(
            f"{API_ROOT}/moderations",
            json={"model": "anthropic:claude-3-5-sonnet", "input": "hello"},
            headers=api_key_header,
        )
    assert resp.status_code == 400
    # Assert literal string — cross-repo error contract.
    payload = resp.json()
    assert payload.pop("error")["message"] == "Provider anthropic does not support moderation"
    assert payload == {"detail": "Provider anthropic does not support moderation"}


def test_moderations_generic_not_implemented_returns_400(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    """any-llm raises NotImplementedError for a feature the provider lacks, so
    without the locked phrasing it is still a refusal, as on the completion routes."""
    with patch(
        "gateway.api.routes.moderations.amoderation",
        new_callable=AsyncMock,
        side_effect=NotImplementedError("some internal implementation gap"),
    ):
        resp = client.post(
            f"{API_ROOT}/moderations",
            json={"model": "openai:omni-moderation-latest", "input": "hello"},
            headers=api_key_header,
        )
    assert resp.status_code == 400
    assert resp.json()["detail"] == "some internal implementation gap"


def test_moderations_logs_usage(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """POST /api/v1/moderations creates a usage log entry on success."""
    mock_resp = _mock_moderation_response()
    user_id = api_key_obj["user_id"]

    with patch(
        "gateway.api.routes.moderations.amoderation",
        new_callable=AsyncMock,
        return_value=mock_resp,
    ):
        resp = client.post(
            f"{API_ROOT}/moderations",
            json={"model": "openai:omni-moderation-latest", "input": "hello"},
            headers=api_key_header,
        )
    assert resp.status_code == 200

    usage_resp = client.get(f"{API_ROOT}/users/{user_id}/usage", headers=master_key_header)
    assert usage_resp.status_code == 200
    logs = usage_resp.json()
    moderation_logs = [log for log in logs if log["endpoint"] == "/v1/moderations" and log["status"] == "success"]
    assert len(moderation_logs) >= 1
    latest = moderation_logs[-1]
    assert latest["prompt_tokens"] is None
    assert latest["completion_tokens"] == 0
    assert latest["total_tokens"] is None
    assert latest["provider"] == "openai"
    assert latest["model"] == "omni-moderation-latest"


def test_moderations_logs_error_on_failure(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """POST /api/v1/moderations logs an error entry when the provider fails."""
    user_id = api_key_obj["user_id"]

    with patch(
        "gateway.api.routes.moderations.amoderation",
        new_callable=AsyncMock,
        side_effect=RuntimeError("provider down"),
    ):
        resp = client.post(
            f"{API_ROOT}/moderations",
            json={"model": "openai:omni-moderation-latest", "input": "hello"},
            headers=api_key_header,
        )
    assert resp.status_code == 502

    usage_resp = client.get(f"{API_ROOT}/users/{user_id}/usage", headers=master_key_header)
    assert usage_resp.status_code == 200
    logs = usage_resp.json()
    error_logs = [log for log in logs if log["endpoint"] == "/v1/moderations" and log["status"] == "error"]
    assert len(error_logs) >= 1
    assert "provider down" in error_logs[-1]["error_message"]


def test_moderations_include_raw_opts_in(
    client: TestClient,
    api_key_header: dict[str, str],
) -> None:
    """POST /api/v1/moderations forwards the include_raw query param to amoderation."""
    mock_resp = _mock_moderation_response()
    with patch(
        "gateway.api.routes.moderations.amoderation",
        new_callable=AsyncMock,
        return_value=mock_resp,
    ) as mock:
        resp = client.post(
            f"{API_ROOT}/moderations?include_raw=true",
            json={"model": "openai:omni-moderation-latest", "input": "hello"},
            headers=api_key_header,
        )
    assert resp.status_code == 200
    assert mock.call_args.kwargs["include_raw"] is True

    with patch(
        "gateway.api.routes.moderations.amoderation",
        new_callable=AsyncMock,
        return_value=mock_resp,
    ) as mock:
        resp = client.post(
            f"{API_ROOT}/moderations",
            json={"model": "openai:omni-moderation-latest", "input": "hello"},
            headers=api_key_header,
        )
    assert resp.status_code == 200
    assert mock.call_args.kwargs["include_raw"] is False


def test_moderations_cost_tracked_with_pricing(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    """POST /api/v1/moderations records a non-zero cost when pricing exists."""
    client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "openai:omni-moderation-latest",
            "input_price_per_million": 2.0,
            "output_price_per_million": 0.0,
            "unit": "request",
        },
        headers=master_key_header,
    )

    mock_resp = _mock_moderation_response()
    user_id = api_key_obj["user_id"]

    with patch(
        "gateway.api.routes.moderations.amoderation",
        new_callable=AsyncMock,
        return_value=mock_resp,
    ):
        resp = client.post(
            f"{API_ROOT}/moderations",
            json={"model": "openai:omni-moderation-latest", "input": "hello"},
            headers=api_key_header,
        )
    assert resp.status_code == 200

    usage_resp = client.get(f"{API_ROOT}/users/{user_id}/usage", headers=master_key_header)
    logs = usage_resp.json()
    moderation_logs = [log for log in logs if log["endpoint"] == "/v1/moderations" and log["status"] == "success"]
    assert len(moderation_logs) >= 1
    latest = moderation_logs[-1]
    assert latest["cost"] is not None
    assert latest["cost"] > 0


def test_moderations_billing_meters_tracked_with_pricing(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
) -> None:
    """POST /api/v1/moderations records auditable charge lines alongside cost."""
    client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "openai:omni-moderation-latest",
            "input_price_per_million": 2.0,
            "output_price_per_million": 0.0,
            "unit": "request",
        },
        headers=master_key_header,
    )

    mock_resp = _mock_moderation_response()

    with patch(
        "gateway.api.routes.moderations.amoderation",
        new_callable=AsyncMock,
        return_value=mock_resp,
    ):
        resp = client.post(
            f"{API_ROOT}/moderations",
            json={"model": "openai:omni-moderation-latest", "input": "hello"},
            headers=api_key_header,
        )
    assert resp.status_code == 200

    usage_resp = client.get(
        f"{API_ROOT}/usage", params={"endpoint": "/v1/moderations", "status": "success"}, headers=master_key_header
    )
    logs = usage_resp.json()
    assert len(logs) >= 1
    latest = logs[0]
    assert latest["billing_meters"] == {"requests": 1}
    assert latest["pricing_breakdown"] == [
        {"meter": "request", "units": 1, "unit_rate": pytest.approx(0.000002), "cost": pytest.approx(0.000002)}
    ]


def test_moderations_unpriced_records_no_charge_lines(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
) -> None:
    """An unpriced moderation is recorded with no cost: unknown, not free."""
    with patch(
        "gateway.api.routes.moderations.amoderation",
        new_callable=AsyncMock,
        return_value=_mock_moderation_response(),
    ):
        resp = client.post(
            f"{API_ROOT}/moderations",
            json={"model": "openai:unpriced-moderation-model", "input": "hello"},
            headers=api_key_header,
        )
    assert resp.status_code == 200

    usage_resp = client.get(
        f"{API_ROOT}/usage", params={"endpoint": "/v1/moderations", "status": "success"}, headers=master_key_header
    )
    latest = usage_resp.json()[0]
    assert latest["cost"] is None
    assert latest["billing_meters"] is None
    assert latest["pricing_breakdown"] is None


def test_moderations_no_warning_when_pricing_missing(
    client: TestClient,
    api_key_header: dict[str, str],
    caplog: Any,
) -> None:
    """POST /api/v1/moderations does not emit the 'No pricing configured' warning."""
    mock_resp = _mock_moderation_response()
    with caplog.at_level(logging.WARNING, logger="gateway"):
        with patch(
            "gateway.api.routes.moderations.amoderation",
            new_callable=AsyncMock,
            return_value=mock_resp,
        ):
            resp = client.post(
                f"{API_ROOT}/moderations",
                json={"model": "openai:omni-moderation-latest", "input": "hello"},
                headers=api_key_header,
            )
    assert resp.status_code == 200
    offending = [r for r in caplog.records if "No pricing configured" in r.getMessage()]
    assert offending == []


def test_a_catalog_token_rate_prices_nothing_a_moderation_reports(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
) -> None:
    """A catalog token rate reads as tokens, and a moderation reports none, so the row keeps no cost.

    The case is an operator pointing this endpoint at a chat model the dataset
    carries: its token rate is never charged as a request rate.
    """
    resp_obj = ModerationResponse(
        id="modr-test",
        model="gpt-4o",
        results=[ModerationResult(flagged=False, categories={}, category_scores={})],
    )
    configure_default_pricing(True)
    try:
        # Pin the premise: without a dataset entry to ignore, the assertions below
        # would pass for the wrong reason and stop guarding anything.
        assert default_model_pricing("openai", "gpt-4o", datetime.now(UTC)) is not None
        with patch("gateway.api.routes.moderations.amoderation", new_callable=AsyncMock, return_value=resp_obj):
            resp = client.post(
                f"{API_ROOT}/moderations",
                json={"model": "openai:gpt-4o", "input": "hello"},
                headers=api_key_header,
            )
        assert resp.status_code == 200
    finally:
        configure_default_pricing(False)

    usage_resp = client.get(
        f"{API_ROOT}/usage", params={"endpoint": "/v1/moderations", "status": "success"}, headers=master_key_header
    )
    latest = usage_resp.json()[0]
    assert latest["model"] == "gpt-4o"
    assert latest["cost"] is None
    assert latest["billing_meters"] is None
    assert latest["pricing_breakdown"] is None


def test_a_free_catalog_model_settles_a_moderation_free(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
) -> None:
    """omni-moderation-latest is in the dataset at $0, and nothing times zero is nothing."""
    resp_obj = ModerationResponse(
        id="modr-test",
        model="omni-moderation-latest",
        results=[ModerationResult(flagged=False, categories={}, category_scores={})],
    )
    configure_default_pricing(True)
    try:
        pricing = default_model_pricing("openai", "omni-moderation-latest", datetime.now(UTC))
        assert pricing is not None and pricing.input_price_per_million == 0
        with patch("gateway.api.routes.moderations.amoderation", new_callable=AsyncMock, return_value=resp_obj):
            resp = client.post(
                f"{API_ROOT}/moderations",
                json={"model": "openai:omni-moderation-latest", "input": "hello"},
                headers=api_key_header,
            )
        assert resp.status_code == 200, resp.text
    finally:
        configure_default_pricing(False)

    usage_resp = client.get(
        f"{API_ROOT}/usage", params={"endpoint": "/v1/moderations", "status": "success"}, headers=master_key_header
    )
    latest = usage_resp.json()[0]
    assert latest["model"] == "omni-moderation-latest"
    assert latest["cost"] == 0.0
    assert latest["billing_meters"] is None


def test_moderations_priced_row_records_its_rate_provenance(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    """A priced pass-through row names the rate that priced it, as a completion's row does."""
    priced = client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "openai:omni-moderation-latest",
            "input_price_per_million": 2.0,
            "output_price_per_million": 0.0,
            "unit": "request",
        },
        headers=master_key_header,
    )
    assert priced.status_code == 200, priced.text

    with patch(
        "gateway.api.routes.moderations.amoderation",
        new_callable=AsyncMock,
        return_value=_mock_moderation_response(),
    ):
        resp = client.post(
            f"{API_ROOT}/moderations",
            json={"model": "openai:omni-moderation-latest", "input": "hello"},
            headers=api_key_header,
        )
    assert resp.status_code == 200

    deadline = time.monotonic() + 3.0
    while True:
        with db_session_factory() as db:
            row = db.execute(select(UsageLog).where(UsageLog.endpoint == "/v1/moderations")).scalar_one_or_none()
        if row is not None:
            break
        assert time.monotonic() < deadline, "the usage row was never written"
        time.sleep(0.1)
    assert row.cost is not None
    assert (row.pricing_source, row.pricing_reference) == ("deployment", "openai:omni-moderation-latest")
    assert row.pricing_effective_at is not None
    assert row.calculated_at == row.timestamp
