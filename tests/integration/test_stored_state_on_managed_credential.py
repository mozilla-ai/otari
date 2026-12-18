"""A request naming provider-side state is refused as such on a managed credential, before any funding step.

Paying cannot make such a request servable, so an unfunded account gets the same 400 a funded one
does. A probe overlay serves ``openai`` on the deployment's key and keeps what the gateway asked of
its billing port; the configured ``azureopenai`` key is the caller's own.
"""

import itertools
import sys
from collections.abc import Callable, Generator
from decimal import Decimal
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import status
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.core.error_codes import ERROR_CODE_HEADER, STORED_STATE_ON_MANAGED_CREDENTIAL
from gateway.models.routing import RoutingConfig
from gateway.models.usage import UsageLog
from gateway.models.users import User
from gateway.services.inference._responses_bridge import REASONING_ITEM_ID_PREFIX
from gateway.services.tenancy.workspace_activation_service import activation_error_category

from .conftest import ALL_KEY_SCOPES, build_test_client
from .test_deployment_paid_billing import MASTER, _price
from .test_responses_route_dispatch import _response, _stream_completed_event, _stream_iter

MODULE = "probe_stored_state"
PROBE_BOOTSTRAP = """
from decimal import Decimal

from gateway.container import Container
from gateway.ports.billing_port import BillingPort, InsufficientFundsError, Sponsorship
from gateway.ports.model_provider_port import HostedCredential, ModelProviderPort

GATES = []  # Every funds gate the gateway ran.
HOLDS = []  # Every hold the gateway placed on the organization.
CLAIM_CALLS = []  # Every sponsorship claim asked for.
CHARGES = []  # Every charge.
STATE = {"funded": False, "offer": False}


class Fleet:
    def __init__(self, session):
        del session

    async def resolve_hosted_credential(self, *, organization_id, workspace_id, provider, model):
        if provider != "openai":
            return None
        return HostedCredential(api_key="fleet-key", api_base=None, response_provider="openai")

    async def get_hosted_models(self, *, organization_id):
        return {"openai": None}


class ProbeBilling:
    def __init__(self, session):
        self.session = session

    async def apply_due_credit(self, *, organization_id):
        pass

    async def require_funds_on_deposit(self, *, organization_id, billed, tools, actor_user_id, api_key_id=None):
        GATES.append(str(organization_id))
        if not STATE["funded"]:
            raise InsufficientFundsError(Decimal("0"), action_url="https://billing.invalid/add")

    async def has_funds_on_deposit(self, *, organization_id, billed, tools, actor_user_id):
        return STATE["funded"]

    async def concurrency_limit(self, *, organization_id, billed, actor_user_id):
        return None

    async def file_allowance(self, *, organization_id, actor_user_id):
        return None

    async def hold(self, *, organization_id, amount, hold_id):
        HOLDS.append(hold_id)

    async def hold_for_call(self, *, organization_id, amount, billed, actor_user_id, api_key_id, lasts, hold_id):
        HOLDS.append(hold_id)
        return Decimal("0")

    async def release_hold(self, *, organization_id, amount, hold_id):
        pass

    async def charge(
        self,
        *,
        organization_id,
        amount,
        billed,
        tools,
        description=None,
        actor_user_id=None,
        api_key_id=None,
        idempotency_key=None,
        sponsored=False,
    ):
        CHARGES.append({"amount": amount, "sponsored": sponsored})

    async def offers_sponsorship(self):
        return STATE["offer"]

    async def sponsor_request(self, request):
        if not STATE["offer"]:
            return None
        return Sponsorship(model="openai:gpt-4o", max_output_tokens=20000, max_prompt_chars=4000, claim="grant")

    async def explain_declined_sponsorship(self, *, organization_id, rule, reason):
        return None

    async def claim_sponsorship(self, *, organization_id, claim, request_id, worst_case):
        CLAIM_CALLS.append(request_id)

    async def release_sponsorship(self, *, organization_id, claim, request_id):
        pass


def register(container: Container) -> None:
    container.bind(ModelProviderPort, Fleet)
    container.bind(BillingPort, ProbeBilling)
"""
FLEET = "openai:gpt-4o"
FLEET_ALT = "openai:gpt-4o-mini"
NATIVE = "azureopenai:gpt-4o"
_NAMES = (f"{MODULE}_{n}" for n in itertools.count())
_STORED = [
    ({"previous_response_id": "resp_abc"}, "previous_response_id"),
    ({"conversation": "conv_abc"}, "conversation"),
    ({"input": [{"type": "item_reference", "id": "msg_abc"}]}, "item_reference"),
]
_STORED_IDS = ["previous-response", "conversation", "item-reference"]
_FOLLOW_UP = [{"type": "function_call_output", "call_id": "call_1", "output": "42"}]


@pytest.fixture(autouse=True)
def _no_ambient_provider_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def probed(
    postgres_url: str, clean_database: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[tuple[TestClient, ModuleType]]:
    name = next(_NAMES)
    (tmp_path / f"{name}.py").write_text(PROBE_BOOTSTRAP)
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop(name, None)
    config = GatewayConfig(
        database_url=postgres_url,
        master_key="test-master-key",
        auto_migrate=False,
        require_pricing=False,
        model_discovery=False,
        providers={
            "azureopenai": {
                "api_key": "sk-azure",
                "api_version": "2024-10-21",
                "api_base": "https://own.openai.azure.com",
            },
        },
        routing=RoutingConfig.model_validate(
            {
                "policies": {
                    "fleet_first": {"select": [{"default": FLEET}], "on_failure": [NATIVE]},
                    "fleet_only": {"select": [{"default": FLEET}], "on_failure": [FLEET_ALT]},
                }
            }
        ),
        bootstrap=f"{name}:register",
    )
    try:
        for client in build_test_client(config):
            yield client, sys.modules[name]
    finally:
        sys.modules.pop(name, None)


def _headers(client: TestClient) -> dict[str, str]:
    for model in (FLEET, FLEET_ALT, NATIVE):
        _price(client, model)
    budget = client.post(f"{API_ROOT}/budgets", json={"max_budget": 1000000.0}, headers=MASTER)
    assert budget.status_code == status.HTTP_200_OK, budget.text
    user = client.post(
        f"{API_ROOT}/users", json={"user_id": "billed", "budget_id": budget.json()["budget_id"]}, headers=MASTER
    )
    assert user.status_code == status.HTTP_200_OK, user.text
    created = client.post(
        f"{API_ROOT}/keys", json={"scopes": ALL_KEY_SCOPES, "key_name": "billed", "user_id": "billed"}, headers=MASTER
    )
    assert created.status_code == status.HTTP_200_OK, created.text
    return {API_KEY_HEADER: f"Bearer {created.json()['key']}"}


def _post(
    client: TestClient, headers: dict[str, str], *, model: str = FLEET, stream: bool = False, **fields: Any
) -> tuple[Any, AsyncMock]:
    body: dict[str, Any] = {"model": model, "input": "Hi", "stream": stream, **fields}
    provider = AsyncMock(side_effect=lambda **_: _stream_iter(_stream_completed_event()) if stream else _response())
    with patch("gateway.api.routes.responses.aresponses", new=provider):
        response = client.post(f"{API_ROOT}/responses", json=body, headers=headers)
        response.read()
    return response, provider


def _rows(make_session: Callable[[], Session]) -> list[UsageLog]:
    with make_session() as db:
        rows = list(db.scalars(select(UsageLog).where(UsageLog.user_id == "billed").order_by(UsageLog.timestamp)))
        db.expunge_all()
    return rows


def _reserved(make_session: Callable[[], Session]) -> Decimal:
    with make_session() as db:
        return db.scalars(select(User.reserved).where(User.user_id == "billed")).one()


def _assert_refused_as_stored_state(response: Any, field: str) -> None:
    assert response.status_code == status.HTTP_400_BAD_REQUEST, response.text
    assert response.headers[ERROR_CODE_HEADER] == STORED_STATE_ON_MANAGED_CREDENTIAL
    assert f"{field} cannot be used on this route" in response.json()["detail"]
    assert "Insufficient funds" not in response.text


def _assert_nothing_was_admitted(probe: ModuleType) -> None:
    assert probe.GATES == []
    assert probe.HOLDS == []
    assert probe.CLAIM_CALLS == []
    assert probe.CHARGES == []


@pytest.mark.parametrize(("fields", "field"), _STORED, ids=_STORED_IDS)
@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
@pytest.mark.parametrize("funded", [False, True], ids=["free", "funded"])
def test_stored_state_is_refused_as_such_whatever_the_account_holds(
    probed: tuple[TestClient, ModuleType],
    db_session_factory: Callable[[], Session],
    fields: dict[str, Any],
    field: str,
    stream: bool,
    funded: bool,
) -> None:
    client, probe = probed
    probe.STATE["funded"] = funded
    headers = _headers(client)

    response, provider = _post(client, headers, stream=stream, **fields)

    _assert_refused_as_stored_state(response, field)
    provider.assert_not_called()
    _assert_nothing_was_admitted(probe)
    (row,) = _rows(db_session_factory)
    assert (row.status, row.status_code, row.error_code) == ("error", 400, STORED_STATE_ON_MANAGED_CREDENTIAL)
    assert activation_error_category(row.status_code, row.error_code) == "invalid_request"
    assert _reserved(db_session_factory) == 0


def test_an_offered_free_request_is_not_claimed_for_stored_state(
    probed: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    client, probe = probed
    probe.STATE["offer"] = True
    headers = _headers(client)

    response, provider = _post(client, headers, previous_response_id="resp_abc")

    _assert_refused_as_stored_state(response, "previous_response_id")
    provider.assert_not_called()
    _assert_nothing_was_admitted(probe)
    assert _reserved(db_session_factory) == 0


@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
@pytest.mark.parametrize("funded", [False, True], ids=["free", "funded"])
def test_a_full_input_follow_up_is_still_served_on_the_managed_credential(
    probed: tuple[TestClient, ModuleType], stream: bool, funded: bool
) -> None:
    client, probe = probed
    probe.STATE["funded"] = funded
    probe.STATE["offer"] = not funded
    headers = _headers(client)

    response, provider = _post(client, headers, stream=stream, input=_FOLLOW_UP)

    assert response.status_code == status.HTTP_200_OK, response.text
    assert provider.call_args.kwargs["api_key"] == "fleet-key"
    assert len(probe.CLAIM_CALLS) == (0 if funded else 1)


@pytest.mark.parametrize(("fields", "field"), _STORED, ids=_STORED_IDS)
@pytest.mark.parametrize("funded", [False, True], ids=["free", "funded"])
def test_a_plan_passes_over_the_managed_candidate_for_the_callers_own(
    probed: tuple[TestClient, ModuleType], fields: dict[str, Any], field: str, funded: bool
) -> None:
    client, probe = probed
    probe.STATE["funded"] = funded
    headers = _headers(client)

    response, provider = _post(client, headers, model="fleet_first", **fields)

    assert response.status_code == status.HTTP_200_OK, response.text
    assert [call.kwargs["api_key"] for call in provider.call_args_list] == ["sk-azure"]
    _assert_nothing_was_admitted(probe)


@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
@pytest.mark.parametrize("funded", [False, True], ids=["free", "funded"])
def test_a_plan_of_managed_candidates_alone_is_refused_as_stored_state(
    probed: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session], stream: bool, funded: bool
) -> None:
    client, probe = probed
    probe.STATE["funded"] = funded
    headers = _headers(client)

    response, provider = _post(client, headers, model="fleet_only", stream=stream, previous_response_id="resp_abc")

    _assert_refused_as_stored_state(response, "previous_response_id")
    provider.assert_not_called()
    _assert_nothing_was_admitted(probe)
    assert {(row.status_code, row.error_code) for row in _rows(db_session_factory)} == {
        (400, STORED_STATE_ON_MANAGED_CREDENTIAL)
    }
    assert _reserved(db_session_factory) == 0


def test_a_plan_serves_a_full_input_follow_up_on_its_managed_head(probed: tuple[TestClient, ModuleType]) -> None:
    client, probe = probed
    probe.STATE["funded"] = True
    headers = _headers(client)

    response, provider = _post(client, headers, model="fleet_first", input=_FOLLOW_UP)

    assert response.status_code == status.HTTP_200_OK, response.text
    assert [call.kwargs["api_key"] for call in provider.call_args_list] == ["fleet-key"]


@pytest.mark.parametrize(("fields", "field"), _STORED, ids=_STORED_IDS)
def test_stored_state_reaches_the_callers_own_credential(
    probed: tuple[TestClient, ModuleType], fields: dict[str, Any], field: str
) -> None:
    client, probe = probed
    headers = _headers(client)

    response, provider = _post(client, headers, model=NATIVE, **fields)

    assert response.status_code == status.HTTP_200_OK, response.text
    assert provider.call_args.kwargs["api_key"] == "sk-azure"
    _assert_nothing_was_admitted(probe)


def test_a_reference_to_a_gateway_minted_item_is_stripped_and_still_served(
    probed: tuple[TestClient, ModuleType],
) -> None:
    client, probe = probed
    probe.STATE["funded"] = True
    headers = _headers(client)
    minted = [{"type": "item_reference", "id": f"{REASONING_ITEM_ID_PREFIX}abc"}, *_FOLLOW_UP]

    response, provider = _post(client, headers, input=minted)

    assert response.status_code == status.HTTP_200_OK, response.text
    assert provider.call_args.kwargs["api_key"] == "fleet-key"


def test_a_real_provider_reference_beside_a_minted_one_is_still_refused(
    probed: tuple[TestClient, ModuleType],
) -> None:
    client, probe = probed
    headers = _headers(client)
    mixed = [
        {"type": "item_reference", "id": f"{REASONING_ITEM_ID_PREFIX}abc"},
        {"type": "item_reference", "id": "msg_abc"},
    ]

    response, provider = _post(client, headers, input=mixed)

    _assert_refused_as_stored_state(response, "item_reference")
    provider.assert_not_called()
    _assert_nothing_was_admitted(probe)


def test_an_offered_claim_does_not_turn_a_plans_own_key_into_a_funds_refusal(
    probed: tuple[TestClient, ModuleType],
) -> None:
    client, probe = probed
    probe.STATE["offer"] = True
    headers = _headers(client)

    response, provider = _post(client, headers, model="fleet_first", previous_response_id="resp_abc")

    assert response.status_code == status.HTTP_200_OK, response.text
    assert provider.call_args.kwargs["api_key"] == "sk-azure"
    _assert_nothing_was_admitted(probe)
