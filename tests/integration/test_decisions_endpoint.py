"""Integration tests for POST /api/v1/decisions and its /api/v1/systemone alias.

The upstream call is stubbed at ``request_decision`` so these exercise the route's
own job: auth, provider selection, the key allow-list, budget reservation and
settlement, the usage row, and how an upstream failure reaches the caller.
"""

import asyncio
import concurrent.futures
import time
from collections.abc import Callable
from dataclasses import replace
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from gateway.adapters.billing_adapter import NullBillingAdapter
from gateway.adapters.rate_limit_store_adapter import InMemoryRateLimitStore
from gateway.api.routes import _passthrough
from gateway.core.config import API_KEY_HEADER, API_ROOT, REQUEST_ID_HEADER, GatewayConfig
from gateway.core.error_codes import ERROR_CODE_HEADER, MODEL_NOT_ALLOWED
from gateway.models.budgets import BudgetReservation
from gateway.models.usage import UsageLog
from gateway.models.users import User
from gateway.rate_limit import UserRateLimiter
from gateway.services.budgets import _ledger as ledger
from gateway.services.budgets import refund_reservation
from gateway.services.inference import DecisionProviderError
from gateway.services.log_writer import SingleLogWriter

from ._interrupts import Request, capped_key, ending_badly, holdings
from .test_passthrough_disconnect import _Request

DECISIONS_USAGE_LABEL = "/v1/decisions"

PAYLOAD: dict[str, Any] = {
    "model": "typesafe:jev-latest",
    "state": "I've been trying to connect Stripe for 3 days and I'm losing sales.",
    "questions": {
        "urgency": {"type": "noul", "instructions": "Does this message express urgency?"},
        "team": {
            "type": "choice",
            "instructions": "Which team should handle this?",
            "criteria": {"billing": None, "technical": "Integrations and outages"},
        },
    },
}

ANSWER: dict[str, Any] = {
    "model": "jev-1.13.0",
    "answers": {
        "urgency": {"type": "noul", "noul": 0.97},
        "team": {
            "type": "choice",
            "choice": "technical",
            "probabilities": {"billing": 0.1, "technical": 0.9},
            "confidence": 0.8,
        },
    },
    "usage": {"input_tokens": 1000, "output_tokens": 10},
}


@pytest.fixture
def test_config(postgres_url: str) -> GatewayConfig:
    """Override the shared config with a TypeSafe and an OpenRouter decisions provider."""
    return GatewayConfig(
        database_url=postgres_url,
        master_key="test-master-key",
        host="127.0.0.1",
        port=8000,
        auto_migrate=False,
        require_pricing=False,
        decision_providers={
            "typesafe": {"api_key": "ts-secret"},
            "openrouter": {"api_key": "or-secret"},
        },
    )


def _mock_decision(answer: dict[str, Any] | None = None, *, side_effect: Exception | None = None) -> Any:
    mock = AsyncMock(return_value=answer if answer is not None else ANSWER, side_effect=side_effect)
    return patch("gateway.api.routes._passthrough.request_decision", mock)


def _decision_rows(client: TestClient, headers: dict[str, str], user_id: str) -> list[dict[str, Any]]:
    resp = client.get(
        f"{API_ROOT}/usage", params={"user_id": user_id, "endpoint": DECISIONS_USAGE_LABEL}, headers=headers
    )
    assert resp.status_code == 200, resp.text
    return [dict(row) for row in resp.json()]


def test_decisions_requires_auth(client: TestClient) -> None:
    assert client.post(f"{API_ROOT}/decisions", json=PAYLOAD).status_code == 401


def test_decisions_returns_the_provider_answer(client: TestClient, api_key_header: dict[str, str]) -> None:
    with _mock_decision() as mock:
        resp = client.post(f"{API_ROOT}/decisions", json=PAYLOAD, headers=api_key_header)

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["answers"]["team"]["choice"] == "technical"
    assert body["answers"]["urgency"]["noul"] == pytest.approx(0.97)
    provider, sent = mock.await_args.args
    assert provider.name == "typesafe"
    # The bare model reaches the provider, and the caller's attribution field does not.
    assert sent == {"model": "jev-latest", "state": PAYLOAD["state"], "questions": PAYLOAD["questions"]}


def test_systemone_alias_serves_the_same_request(client: TestClient, api_key_header: dict[str, str]) -> None:
    with _mock_decision():
        resp = client.post(f"{API_ROOT}/systemone", json=PAYLOAD, headers=api_key_header)
    assert resp.status_code == 200, resp.text
    assert resp.json()["model"] == "jev-1.13.0"


def test_decisions_forwards_images(client: TestClient, api_key_header: dict[str, str]) -> None:
    images = ["data:image/png;base64,iVBORw0KGgo="]
    with _mock_decision() as mock:
        resp = client.post(f"{API_ROOT}/decisions", json={**PAYLOAD, "images": images}, headers=api_key_header)
    assert resp.status_code == 200, resp.text
    assert mock.await_args.args[1]["images"] == images


def test_decisions_refuses_a_remote_image_url(client: TestClient, api_key_header: dict[str, str]) -> None:
    with _mock_decision() as mock:
        resp = client.post(
            f"{API_ROOT}/decisions",
            json={**PAYLOAD, "images": ["https://example.com/a.png"]},
            headers=api_key_header,
        )
    assert resp.status_code == 422
    mock.assert_not_awaited()


def test_decisions_unknown_provider_is_400_and_logged(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    with _mock_decision() as mock:
        resp = client.post(f"{API_ROOT}/decisions", json={**PAYLOAD, "model": "nope:jev"}, headers=api_key_header)
    assert resp.status_code == 400
    assert "decision provider" in resp.json()["detail"]
    mock.assert_not_awaited()

    rows = _decision_rows(client, master_key_header, api_key_obj["user_id"])
    assert [(row["status"], row["status_code"]) for row in rows] == [("error", 400)]


def test_decisions_master_key_requires_user(client: TestClient, master_key_header: dict[str, str]) -> None:
    with _mock_decision():
        resp = client.post(f"{API_ROOT}/decisions", json=PAYLOAD, headers=master_key_header)
    assert resp.status_code == 400


def test_decisions_honors_the_keys_model_allowlist(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    client.post(f"{API_ROOT}/users", json={"user_id": "narrow-user"}, headers=master_key_header)
    key = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "narrow-key", "user_id": "narrow-user", "allowed_models": ["openai:gpt-4o"]},
        headers=master_key_header,
    ).json()
    headers = {API_KEY_HEADER: f"Bearer {key['key']}"}

    with _mock_decision():
        refused = client.post(f"{API_ROOT}/decisions", json=PAYLOAD, headers=headers)
    assert refused.status_code == 403
    assert refused.headers[ERROR_CODE_HEADER] == MODEL_NOT_ALLOWED
    with db_session_factory() as db:
        assert list(db.scalars(select(UsageLog.error_code).where(UsageLog.user_id == "narrow-user"))) == [
            MODEL_NOT_ALLOWED
        ]

    granted = client.patch(
        f"{API_ROOT}/keys/{key['id']}",
        json={"allowed_models": ["openai:gpt-4o", "typesafe:jev-latest"]},
        headers=master_key_header,
    )
    assert granted.status_code == 200, granted.text
    with _mock_decision():
        assert client.post(f"{API_ROOT}/decisions", json=PAYLOAD, headers=headers).status_code == 200


def test_decisions_bills_the_configured_token_rate(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    client.post(
        f"{API_ROOT}/pricing",
        json={"model_key": "typesafe:jev-latest", "input_price_per_million": 2.0, "output_price_per_million": 10.0},
        headers=master_key_header,
    )
    user_id = api_key_obj["user_id"]

    with _mock_decision():
        assert client.post(f"{API_ROOT}/decisions", json=PAYLOAD, headers=api_key_header).status_code == 200

    (row,) = _decision_rows(client, master_key_header, user_id)
    assert row["status"] == "success"
    assert (row["model"], row["provider"]) == ("jev-latest", "typesafe")
    assert (row["prompt_tokens"], row["completion_tokens"], row["total_tokens"]) == (1000, 10, 1010)
    # 1000 input tokens at $2/M plus 10 output tokens at $10/M.
    assert float(row["cost"]) == pytest.approx(0.0021)
    user = client.get(f"{API_ROOT}/users/{user_id}", headers=master_key_header).json()
    assert user["reserved"] == pytest.approx(0.0)


def test_a_decision_line_names_the_rules_that_changed_its_price(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    long = {"context": {"gt": 500}}
    created = client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "typesafe:jev-latest",
            "rates": {
                "text": {"input": {"price": 2, "overrides": [{"when": long, "price": 4}]}, "output": {"price": 10}}
            },
        },
        headers=master_key_header,
    )
    assert created.status_code == 200, created.text

    with _mock_decision():
        assert client.post(f"{API_ROOT}/decisions", json=PAYLOAD, headers=api_key_header).status_code == 200

    (row,) = _decision_rows(client, master_key_header, api_key_obj["user_id"])
    # 1000 input tokens at the long-context $4/M plus 10 output tokens at $10/M.
    assert float(row["cost"]) == pytest.approx(0.0041)
    assert {line["meter"]: line.get("rules") for line in row["pricing_breakdown"]} == {"input": [long], "output": None}


def test_decisions_falls_back_to_the_provider_reported_cost(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    answer = {**ANSWER, "usage": {**ANSWER["usage"], "cost": 0.0042}}
    with _mock_decision(answer):
        resp = client.post(
            f"{API_ROOT}/decisions",
            json={**PAYLOAD, "model": "openrouter:typesafe/jev-1.13"},
            headers=api_key_header,
        )
    assert resp.status_code == 200, resp.text

    (row,) = _decision_rows(client, master_key_header, api_key_obj["user_id"])
    assert (row["model"], row["provider"]) == ("typesafe/jev-1.13", "openrouter")
    assert float(row["cost"]) == pytest.approx(0.0042)


@pytest.mark.parametrize(
    ("upstream_status", "caller_status"),
    [(422, 400), (400, 400), (501, 400), (429, 429), (401, 424), (403, 424), (529, 502), (None, 502)],
)
def test_decisions_maps_provider_failures_and_refunds(
    client: TestClient,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    upstream_status: int | None,
    caller_status: int,
) -> None:
    failure = DecisionProviderError("typesafe decisions failed", status_code=upstream_status)
    with _mock_decision(side_effect=failure):
        resp = client.post(f"{API_ROOT}/decisions", json=PAYLOAD, headers=api_key_header)
    assert resp.status_code == caller_status
    assert "typesafe" not in resp.json()["detail"], "the upstream text stays out of the response"

    user_id = api_key_obj["user_id"]
    (row,) = _decision_rows(client, master_key_header, user_id)
    assert row["status"] == "error"
    user = client.get(f"{API_ROOT}/users/{user_id}", headers=master_key_header).json()
    assert user["reserved"] == pytest.approx(0.0)


def test_decisions_unreadable_answer_is_502(client: TestClient, api_key_header: dict[str, str]) -> None:
    with _mock_decision({"answers": "not a map"}):
        resp = client.post(f"{API_ROOT}/decisions", json=PAYLOAD, headers=api_key_header)
    assert resp.status_code == 502


def test_decisions_negative_provider_cost_is_502(client: TestClient, api_key_header: dict[str, str]) -> None:
    answer = {"model": "jev", "answers": {}, "usage": {"input_tokens": 1, "output_tokens": 1, "cost": -1.0}}
    with _mock_decision(answer):
        resp = client.post(f"{API_ROOT}/decisions", json=PAYLOAD, headers=api_key_header)
    assert resp.status_code == 502


def test_decisions_is_budget_enforced(client: TestClient, master_key_header: dict[str, str]) -> None:
    client.post(
        f"{API_ROOT}/pricing",
        json={"model_key": "typesafe:jev-latest", "input_price_per_million": 2.0, "output_price_per_million": 10.0},
        headers=master_key_header,
    )
    budget = client.post(f"{API_ROOT}/budgets", json={"max_budget": 0.0}, headers=master_key_header).json()
    client.post(
        f"{API_ROOT}/users", json={"user_id": "capped", "budget_id": budget["budget_id"]}, headers=master_key_header
    )
    key = client.post(
        f"{API_ROOT}/keys", json={"key_name": "capped-key", "user_id": "capped"}, headers=master_key_header
    ).json()

    with _mock_decision() as mock:
        resp = client.post(f"{API_ROOT}/decisions", json=PAYLOAD, headers={API_KEY_HEADER: f"Bearer {key['key']}"})
    assert resp.status_code == 403
    mock.assert_not_awaited()

    rows = _decision_rows(client, master_key_header, "capped")
    assert [(row["status"], row["status_code"]) for row in rows] == [("error", 403)]


def test_decisions_reserves_against_the_token_limit(client: TestClient, master_key_header: dict[str, str]) -> None:
    budget = client.post(f"{API_ROOT}/budgets", json={"token_limit": 10}, headers=master_key_header).json()
    client.post(
        f"{API_ROOT}/users",
        json={"user_id": "token-capped", "budget_id": budget["budget_id"]},
        headers=master_key_header,
    )
    key = client.post(
        f"{API_ROOT}/keys", json={"key_name": "token-key", "user_id": "token-capped"}, headers=master_key_header
    ).json()

    with _mock_decision() as mock:
        resp = client.post(f"{API_ROOT}/decisions", json=PAYLOAD, headers={API_KEY_HEADER: f"Bearer {key['key']}"})
    assert resp.status_code == 403
    assert "token" in resp.json()["detail"]
    mock.assert_not_awaited()


def test_a_service_keys_decisions_are_throttled_by_its_owners_limit(
    client: TestClient, master_key_header: dict[str, str], db_session: Session
) -> None:
    """An end user shares its key owner's limit, so it is never charged a bucket of its own."""
    client.post(f"{API_ROOT}/pricing", json={"model_key": "typesafe:jev-latest"}, headers=master_key_header)
    key = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "svc-throttled", "user_id": "svc-throttled", "is_service_key": True},
        headers=master_key_header,
    )
    assert key.status_code == 200, key.text
    headers = {API_KEY_HEADER: f"Bearer {key.json()['key']}"}
    client.app.state.rate_limiter = UserRateLimiter(InMemoryRateLimitStore(), 2)  # type: ignore[attr-defined]

    with _mock_decision():
        statuses = [
            client.post(f"{API_ROOT}/decisions", json={**PAYLOAD, "user": end_user}, headers=headers).status_code
            for end_user in ("customer-1", "customer-2", "customer-3")
        ]

    assert statuses == [200, 200, 429]
    db_session.expire_all()
    owner = db_session.query(User).filter(User.user_id == "svc-throttled").one()
    assert owner.current_requests == 0
    assert (
        db_session.query(User)
        .filter(User.parent_user_id == "svc-throttled", User.external_id == "customer-3")
        .one_or_none()
        is None
    )


def test_decisions_require_pricing_refuses_an_unpriced_model(
    client: TestClient, test_config: GatewayConfig, api_key_header: dict[str, str]
) -> None:
    test_config.require_pricing = True
    try:
        with _mock_decision() as mock:
            resp = client.post(f"{API_ROOT}/decisions", json=PAYLOAD, headers=api_key_header)
    finally:
        test_config.require_pricing = False
    assert resp.status_code == 402
    assert resp.json()["code"] == "pricing_required"
    mock.assert_not_awaited()


def test_a_decision_is_answered_and_recorded_under_its_request_id(
    client: TestClient, api_key_header: dict[str, str]
) -> None:
    with _mock_decision():
        resp = client.post(f"{API_ROOT}/decisions", json=PAYLOAD, headers=api_key_header)
    assert resp.status_code == 200, resp.text
    request_id = resp.headers[REQUEST_ID_HEADER]

    deadline = time.monotonic() + 3.0
    while (
        settled := client.get(f"{API_ROOT}/usage/requests/{request_id}", headers=api_key_header)
    ).status_code == 404 and time.monotonic() < deadline:
        time.sleep(0.1)
    assert settled.status_code == 200, settled.text
    assert settled.json()["status"] == "success"
    assert settled.json()["total_tokens"] == 1010


def test_a_refused_decision_carries_its_request_id(client: TestClient, api_key_header: dict[str, str]) -> None:
    with _mock_decision():
        resp = client.post(f"{API_ROOT}/decisions", json={**PAYLOAD, "model": "nope:jev"}, headers=api_key_header)
    assert resp.status_code == 400
    assert resp.headers[REQUEST_ID_HEADER]


@pytest.mark.parametrize(
    ("filters", "is_served"),
    [
        ({"blocked_providers": ["typesafe"]}, False),
        ({"allowed_providers": ["openrouter"]}, False),
        ({"allowed_providers": ["typesafe"]}, True),
        ({"blocked_providers": ["openrouter"]}, True),
    ],
)
def test_a_decision_reaches_only_a_provider_the_filters_allow(
    client: TestClient,
    api_key_header: dict[str, str],
    master_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    filters: dict[str, list[str]],
    is_served: bool,
) -> None:
    saved = client.put(f"{API_ROOT}/organizations/me/provider-filters", json=filters, headers=master_key_header)
    assert saved.status_code == 200, saved.text

    with _mock_decision() as mock:
        resp = client.post(f"{API_ROOT}/decisions", json=PAYLOAD, headers=api_key_header)

    assert mock.await_count == int(is_served)
    [row] = _decision_rows(client, master_key_header, api_key_obj["user_id"])
    if is_served:
        assert resp.status_code == 200, resp.text
        assert row["status"] == "success"
    else:
        assert resp.status_code == 403, resp.text
        assert resp.headers["Otari-Error-Code"] == "provider_filtered"
        assert (row["status"], row["error_code"]) == ("error", "provider_filtered")


def _budgeted_key(client: TestClient, master_key_header: dict[str, str]) -> dict[str, str]:
    budget = client.post(f"{API_ROOT}/budgets", json={"max_budget": 100.0}, headers=master_key_header).json()
    user = client.post(
        f"{API_ROOT}/users",
        json={"user_id": "dropped", "budget_id": budget["budget_id"]},
        headers=master_key_header,
    )
    assert user.status_code == 200, user.text
    key = client.post(
        f"{API_ROOT}/keys", json={"key_name": "dropped", "user_id": "dropped"}, headers=master_key_header
    ).json()
    return {API_KEY_HEADER: f"Bearer {key['key']}"}


def _post_dropped(client: TestClient, headers: dict[str, str], request: _Request, *, fails: bool = False) -> None:
    """Post a decision whose task the test cancels, as a forced stop does."""

    async def answer(*_args: Any) -> dict[str, Any]:
        request.remember()
        if fails:
            raise DecisionProviderError("upstream said no", status_code=500)
        return ANSWER

    with (
        patch("gateway.api.routes._passthrough.request_decision", answer),
        pytest.raises((asyncio.CancelledError, concurrent.futures.CancelledError)),
    ):
        client.post(f"{API_ROOT}/decisions", json=PAYLOAD, headers=headers)


@pytest.mark.parametrize("cancelled_on", ["first-settle", "second-settle", "second-settle-that-fails"])
def test_a_served_decision_cancelled_while_it_settles_ends_on_the_cancellation(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    cancelled_on: str,
) -> None:
    client.post(
        f"{API_ROOT}/pricing",
        json={"model_key": "typesafe:jev-latest", "input_price_per_million": 2.0, "output_price_per_million": 10.0},
        headers=master_key_header,
    )
    headers = _budgeted_key(client, master_key_header)
    request = _Request()
    claim = ledger.try_terminate
    claims = 0

    async def claiming(db: Any, reservation_id: str | None, status: Any) -> bool:
        nonlocal claims
        claimed = await claim(db, reservation_id, status)
        claims += 1
        if cancelled_on != "first-settle" and claims == 1:
            raise RuntimeError("settlement lost")
        if claims == (1 if cancelled_on == "first-settle" else 2):
            request.cancel()
            await asyncio.sleep(0.05)
            if cancelled_on == "second-settle-that-fails":
                raise RuntimeError("settlement lost again")
        return claimed

    with patch.object(ledger, "try_terminate", claiming):
        _post_dropped(client, headers, request)

    charged = cancelled_on != "second-settle-that-fails"
    user = client.get(f"{API_ROOT}/users/dropped", headers=master_key_header).json()
    assert user["spend"] == pytest.approx(0.0021 if charged else 0.0)
    assert user["reserved"] == pytest.approx(0.0)
    assert [row["status"] for row in _decision_rows(client, master_key_header, "dropped")] == ["success"]
    with db_session_factory() as db:
        assert list(db.scalars(select(BudgetReservation.status))) == ["settled" if charged else "released"]


def test_a_failed_decision_cancelled_while_its_row_is_written_holds_nothing(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    headers = _budgeted_key(client, master_key_header)
    request = _Request()
    put = SingleLogWriter.put

    async def cancelling_put(writer: SingleLogWriter, log: UsageLog) -> bool:
        request.cancel()
        await asyncio.sleep(0.05)
        return await put(writer, log)

    with patch.object(SingleLogWriter, "put", cancelling_put):
        _post_dropped(client, headers, request, fails=True)

    with db_session_factory() as db:
        assert list(db.scalars(select(BudgetReservation.status))) == ["released"]
    assert [row["status"] for row in _decision_rows(client, master_key_header, "dropped")] == ["error"]


# Each await between the reservation and the answer: (owner, name, whether the call lands before the stop).
_DECISION_AWAITS: dict[str, tuple[Any, str, bool]] = {
    "reserve": (_passthrough, "reserve_budget", True),
    "quoted-hold": (NullBillingAdapter, "hold", True),
    "due-credit": (NullBillingAdapter, "apply_due_credit", False),
    "funds-gate": (NullBillingAdapter, "require_funds_on_deposit", False),
    "hold": (NullBillingAdapter, "hold", True),
    "commit": (_passthrough, "release_session", True),
    "dispatch": (_passthrough, "request_decision", False),
    "failed-row": (SingleLogWriter, "put", False),
    "charge": (NullBillingAdapter, "charge", False),
}


@pytest.mark.parametrize(
    ("awaited", "how"),
    [
        *((awaited, "cancelled") for awaited in _DECISION_AWAITS),
        ("quoted-hold", "twice"),
        ("hold", "twice"),
        ("dispatch", "twice"),
        ("quoted-hold", "fails"),
        ("funds-gate", "fails"),
        ("hold", "fails"),
    ],
)
def test_a_decision_stopped_part_way_holds_nothing(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    awaited: str,
    how: str,
) -> None:
    client.post(
        f"{API_ROOT}/pricing",
        json={"model_key": "typesafe:jev-latest", "input_price_per_million": 2.0, "output_price_per_million": 10.0},
        headers=master_key_header,
    )
    headers = capped_key(client, master_key_header)
    request = Request()
    held: set[str] = set()
    placing, releasing = NullBillingAdapter.hold, NullBillingAdapter.release_hold

    async def hold(port: NullBillingAdapter, **kwargs: Any) -> None:
        await placing(port, **kwargs)
        held.add(kwargs["hold_id"])

    async def release_hold(port: NullBillingAdapter, **kwargs: Any) -> None:
        await releasing(port, **kwargs)
        held.discard(kwargs["hold_id"])

    async def answer(*_args: Any) -> dict[str, Any]:
        if awaited == "failed-row":
            raise DecisionProviderError("upstream said no", status_code=500)
        return ANSWER

    resolving = _passthrough.SelectorDecision.resolve

    def resolve(call: Any) -> Any:
        request.remember()
        quote = resolving(call)
        return replace(quote, charge=Decimal("0.0021")) if awaited == "quoted-hold" else quote

    with (
        patch.object(_passthrough.SelectorDecision, "resolve", resolve),
        patch.object(NullBillingAdapter, "hold", hold),
        patch.object(NullBillingAdapter, "release_hold", release_hold),
        patch.object(_passthrough, "request_decision", answer),
    ):
        owner, name, landed = _DECISION_AWAITS[awaited]
        stopped = request.stopping(getattr(owner, name), how=how, landed=landed and how != "fails")
        undoing = refund_reservation
        if how == "twice":
            undoing = request.stopping(undoing)
        with (
            patch.object(owner, name, stopped),
            patch.object(_passthrough, "refund_reservation", undoing),
            ending_badly(),
        ):
            client.post(f"{API_ROOT}/decisions", json=PAYLOAD, headers=headers)

    assert request.stopped == (2 if how == "twice" else 1)
    charged = awaited == "charge"
    assert holdings(db_session_factory) == ((Decimal("0.0021"), ["settled"]) if charged else (Decimal(0), ["released"]))
    assert held == set()
    if how == "fails":
        (row,) = _decision_rows(client, master_key_header, "held")
        assert row["status_code"] == 503
