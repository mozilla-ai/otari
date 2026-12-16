"""The Tinfoil relay on a deployment-paid credential: the hosted key, the funds gate, and one charge per request.

A probe overlay binds ``ModelProviderPort`` to a fleet that serves ``tinfoil``
and ``BillingPort`` to a ledger, as in ``test_deployment_paid_billing.py``. A
charge reaches the ledger only when the session it was written on commits, so
one recorded and never committed shows up as missing. No ``tinfoil`` provider is
declared, so only the fleet can credential a request.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import itertools
import sys
import threading
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from gateway.api.deps import get_log_writer
from gateway.api.routes import tinfoil
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.core.error_codes import ERROR_CODE_HEADER, INSUFFICIENT_FUNDS
from gateway.services import budgets
from gateway.services.providers import TinfoilAnswerLostError

from .conftest import build_test_client, declared_test_providers, shared_test_config
from .test_tinfoil_relay_route import (
    CIPHERTEXT,
    ENCLAVE_EVIDENCE,
    FakeRelay,
    _headers,
    _reserved,
    _rows,
    _set_price,
)

FLEET_KEY = "fleet-tinfoil-key"
# 1000 input tokens at $1/M and 2000 output tokens at $2/M, the rate _set_price sets.
COST = Decimal("0.005")

PROBE_BOOTSTRAP = f"""
from decimal import Decimal

from gateway.container import Container
from gateway.ports.billing_port import BillingPort, InsufficientFundsError
from gateway.ports.model_provider_port import HostedCredential, ModelProviderPort

LEDGER = []  # What landed: a session's charges move here when it commits.
PENDING = {{}}
SESSIONS = []
FUNDS = {{"available": Decimal("10")}}
FAULTS = set()
LIMIT = {{"concurrency": None}}


class Fleet:
    def __init__(self, session):
        del session

    async def resolve_hosted_credential(self, *, organization_id, workspace_id, provider, model):
        if provider != "tinfoil":
            return None
        return HostedCredential(api_key="{FLEET_KEY}", api_base=None, response_provider="tinfoil")

    async def get_hosted_models(self, *, organization_id):
        return {{"tinfoil": None}}


class ProbeBilling(BillingPort):
    def __init__(self, session):
        self.session = session
        SESSIONS.append(session)

    async def apply_due_credit(self, *, organization_id):
        return None

    async def require_funds_on_deposit(self, *, organization_id, billed, tools, actor_user_id, api_key_id=None):
        if "funds" in FAULTS:
            raise RuntimeError("billing down")
        if FUNDS["available"] <= 0:
            raise InsufficientFundsError(FUNDS["available"], action_url="https://otari.example/billing")

    async def has_funds_on_deposit(self, *, organization_id, billed, tools, actor_user_id):
        return FUNDS["available"] > 0

    async def concurrency_limit(self, *, organization_id, billed, actor_user_id):
        return LIMIT["concurrency"]

    async def hold(self, *, organization_id, amount, hold_id):
        raise AssertionError("the relay takes no holds on funds")

    async def release_hold(self, *, organization_id, amount, hold_id):
        raise AssertionError("the relay takes no holds on funds")

    async def charge(self, *, organization_id, amount, billed, tools, description=None, **attribution):
        PENDING.setdefault(id(self.session), []).append((amount, description, billed.model))


def register(container: Container) -> None:
    container.bind(ModelProviderPort, Fleet)
    container.bind(BillingPort, ProbeBilling)
"""

_NAMES = (f"probe_tinfoil_funding_{n}" for n in itertools.count())


@pytest.fixture(scope="session")
def test_config(postgres_url: str) -> GatewayConfig:
    return shared_test_config(postgres_url, declared_test_providers())


@contextmanager
def _session_ledger(probe: ModuleType) -> Iterator[None]:
    """Land a probe session's charges when it commits, and drop them when it rolls back or closes."""
    commit, rollback, close = AsyncSession.commit, AsyncSession.rollback, AsyncSession.close

    async def committed(self: AsyncSession) -> None:
        await commit(self)
        if any(self is session for session in probe.SESSIONS):
            probe.LEDGER.extend(probe.PENDING.pop(id(self), []))

    async def rolled_back(self: AsyncSession) -> None:
        await rollback(self)
        probe.PENDING.pop(id(self), None)

    async def closed(self: AsyncSession) -> None:
        await close(self)
        probe.PENDING.pop(id(self), None)

    with (
        patch.object(AsyncSession, "commit", committed),
        patch.object(AsyncSession, "rollback", rolled_back),
        patch.object(AsyncSession, "close", closed),
    ):
        yield


@pytest.fixture
def funded(
    test_config: GatewayConfig, clean_database: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[tuple[TestClient, ModuleType]]:
    name = next(_NAMES)
    (tmp_path / f"{name}.py").write_text(PROBE_BOOTSTRAP)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delenv("TINFOIL_API_KEY", raising=False)
    sys.modules.pop(name, None)
    config = test_config.model_copy(update={"bootstrap": f"{name}:register"})
    try:
        for client in build_test_client(config):
            probe = sys.modules[name]
            with _session_ledger(probe):
                yield client, probe
    finally:
        sys.modules.pop(name, None)


@pytest.fixture
def client(funded: tuple[TestClient, ModuleType]) -> TestClient:
    return funded[0]


@pytest.fixture
def probe(funded: tuple[TestClient, ModuleType]) -> ModuleType:
    return funded[1]


@pytest.fixture
def relay(client: TestClient, master_key_header: dict[str, str]) -> Generator[FakeRelay]:
    _set_price(client, master_key_header)
    fake = FakeRelay()
    client.app.dependency_overrides[tinfoil._relay] = lambda: fake  # type: ignore[attr-defined]
    try:
        yield fake
    finally:
        client.app.dependency_overrides.pop(tinfoil._relay, None)  # type: ignore[attr-defined]


def _send(client: TestClient, api_key_header: dict[str, str]) -> Any:
    return client.post(f"{API_ROOT}/tinfoil/chat/completions", content=CIPHERTEXT, headers=_headers(api_key_header))


def _charges(probe: ModuleType) -> list[Decimal]:
    return [amount for amount, _, _ in probe.LEDGER]


def test_a_hosted_tinfoil_key_serves_and_charges_the_organization_once(
    client: TestClient,
    relay: FakeRelay,
    probe: ModuleType,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    response = _send(client, api_key_header)

    assert response.status_code == 200
    sent_headers = {name.lower(): value for name, value in relay.sent[0][2]}
    assert sent_headers["authorization"] == f"Bearer {FLEET_KEY}"
    [row] = _rows(db_session_factory)
    assert row.deployment_paid is True
    assert row.cost == COST
    assert probe.LEDGER == [(COST, "tinfoil:gpt-oss-120b", "gpt-oss-120b")]
    assert _reserved(db_session_factory) == 0


def test_a_deployment_paid_search_is_charged_with_the_request(
    client: TestClient,
    relay: FakeRelay,
    probe: ModuleType,
    api_key_header: dict[str, str],
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    priced = client.post(
        f"{API_ROOT}/pricing",
        json={"model_key": "tinfoil:web_search", "input_price_per_million": 50_000.0, "output_price_per_million": 0.0},
        headers=master_key_header,
    )
    assert priced.status_code == 200, priced.text
    relay.usage_trailer = "prompt=1000,completion=2000,web_search_calls=1,cost_usd=9"

    _send(client, api_key_header)

    [row] = _rows(db_session_factory)
    assert row.deployment_paid is True
    assert row.tool_cost == Decimal("0.05")
    assert row.cost == row.deployment_paid_cost == COST + Decimal("0.05")
    assert _charges(probe) == [row.cost]


def _budgeted_key(client: TestClient, master_key_header: dict[str, str]) -> dict[str, str]:
    """An Otari key whose user has a budget, so a request takes a hold that can be seen."""
    budget = client.post(f"{API_ROOT}/budgets", json={"max_budget": 100.0}, headers=master_key_header)
    assert budget.status_code == 200, budget.text
    user = client.post(
        f"{API_ROOT}/users",
        json={"user_id": "funded", "budget_id": budget.json()["budget_id"]},
        headers=master_key_header,
    )
    assert user.status_code == 200, user.text
    created = client.post(
        f"{API_ROOT}/keys", json={"key_name": "funded", "user_id": "funded"}, headers=master_key_header
    )
    assert created.status_code == 200, created.text
    return {"Authorization": f"Bearer {created.json()['key']}"}


def test_a_refusal_for_funds_releases_the_hold_it_took(
    client: TestClient,
    relay: FakeRelay,
    probe: ModuleType,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    held: list[Any] = []
    reserve = budgets.reserve_budget

    async def spy(*args: Any, **kwargs: Any) -> Any:
        handle = await reserve(*args, **kwargs)
        held.append(handle)
        return handle

    monkeypatch.setattr(tinfoil, "reserve_budget", spy)
    probe.FUNDS["available"] = Decimal(0)

    response = _send(client, _budgeted_key(client, master_key_header))

    assert response.status_code == 402
    assert held, "the request took no hold, so this test proves nothing"
    assert _reserved(db_session_factory) == 0


def test_an_organization_without_funds_is_refused_before_anything_is_sent(
    client: TestClient,
    relay: FakeRelay,
    probe: ModuleType,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    probe.FUNDS["available"] = Decimal(0)

    response = _send(client, api_key_header)

    assert response.status_code == 402
    assert response.headers[ERROR_CODE_HEADER] == INSUFFICIENT_FUNDS
    assert relay.sent == []
    assert probe.LEDGER == []
    assert _reserved(db_session_factory) == 0


def test_a_funds_check_that_fails_refuses_and_refunds(
    client: TestClient,
    relay: FakeRelay,
    probe: ModuleType,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    probe.FAULTS.add("funds")

    response = _send(client, api_key_header)

    assert response.status_code == 503
    assert relay.sent == []
    assert probe.LEDGER == []
    assert _reserved(db_session_factory) == 0


@pytest.mark.parametrize("outcome", ["no usage", "encrypted server error", "lost answer"])
def test_a_request_charged_its_hold_charges_the_organization_the_hold_once(
    client: TestClient,
    relay: FakeRelay,
    probe: ModuleType,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    outcome: str,
) -> None:
    if outcome == "no usage":
        relay.usage_trailer = None
    elif outcome == "encrypted server error":
        relay.status_code, relay.usage_trailer = 502, None
    else:
        relay.crash = TinfoilAnswerLostError("inference.tinfoil.sh sent no response", enclave=ENCLAVE_EVIDENCE)

    _send(client, api_key_header)

    [row] = _rows(db_session_factory)
    assert row.cost is not None
    assert row.cost > 0
    assert _charges(probe) == [row.cost]
    assert _reserved(db_session_factory) == 0


@pytest.mark.parametrize(("status_code", "sealed"), [(400, True), (503, False)])
def test_a_refunded_request_charges_the_organization_nothing(
    client: TestClient,
    relay: FakeRelay,
    probe: ModuleType,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    status_code: int,
    sealed: bool,
) -> None:
    relay.status_code, relay.usage_trailer, relay.sealed = status_code, None, sealed

    _send(client, api_key_header)

    [row] = _rows(db_session_factory)
    assert row.cost is None
    assert probe.LEDGER == []
    assert _reserved(db_session_factory) == 0


def test_a_settlement_whose_commit_fails_charges_the_hold_once_to_budget_and_organization(
    client: TestClient,
    relay: FakeRelay,
    probe: ModuleType,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reconcile = budgets.reconcile_reservation
    calls: list[Decimal] = []

    async def failing_once(*args: Any, **kwargs: Any) -> None:
        calls.append(args[2])
        if len(calls) == 1:
            msg = "the settlement's database went away"
            raise RuntimeError(msg)
        await reconcile(*args, **kwargs)

    monkeypatch.setattr(tinfoil, "reconcile_reservation", failing_once)

    _send(client, api_key_header)
    _rows(db_session_factory)

    # The charge staged with the failed settlement was discarded with it, and the fallback charged the
    # hold to the budget and the organization alike, once.
    assert calls[0] == COST
    assert len(calls) == 2
    assert _charges(probe) == [calls[1]]
    assert calls[1] > COST
    assert _reserved(db_session_factory) == 0


def test_a_refused_request_whose_report_fails_is_refunded_not_charged(
    client: TestClient,
    relay: FakeRelay,
    probe: ModuleType,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    relay.status_code, relay.usage_trailer = 400, None
    # Fails while writing the refusal note, before the refund runs.
    from gateway.services.inference import _tinfoil_settlement

    monkeypatch.setattr(_tinfoil_settlement, "_SEALED_REFUSAL_NOTE", None)

    _send(client, api_key_header)

    assert probe.LEDGER == []
    assert _reserved(db_session_factory) == 0


def test_a_budget_exempt_key_cannot_use_an_unpriced_hosted_model(
    client: TestClient,
    probe: ModuleType,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    fake = FakeRelay()
    client.app.dependency_overrides[tinfoil._relay] = lambda: fake  # type: ignore[attr-defined]
    created = client.post(
        f"{API_ROOT}/keys", json={"key_name": "exempt", "exclude_from_budget": True}, headers=master_key_header
    )
    assert created.status_code == 200, created.text
    exempt = {"Authorization": f"Bearer {created.json()['key']}"}

    response = client.post(f"{API_ROOT}/tinfoil/chat/completions", content=CIPHERTEXT, headers=_headers(exempt))

    assert response.status_code == 402
    assert fake.sent == []
    assert probe.LEDGER == []


def test_an_admission_that_does_not_commit_is_not_served(
    client: TestClient,
    relay: FakeRelay,
    probe: ModuleType,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def failed_commit(db: Any) -> bool:
        return False

    monkeypatch.setattr(tinfoil, "release_session", failed_commit)

    response = _send(client, api_key_header)

    assert response.status_code == 503
    assert relay.sent == []
    assert probe.LEDGER == []
    assert _reserved(db_session_factory) == 0


def test_the_organizations_concurrency_limit_holds_on_the_relay(
    client: TestClient,
    relay: FakeRelay,
    probe: ModuleType,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probe.LIMIT["concurrency"] = 1
    monkeypatch.setattr(tinfoil, "_ORGANIZATION_SLOT_WAIT_SEC", 0.3)
    release = threading.Event()
    entered = threading.Event()
    send = relay.send

    async def held(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        while not release.is_set():
            await asyncio.sleep(0.02)
        return await send(*args, **kwargs)

    monkeypatch.setattr(relay, "send", held)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(_send, client, api_key_header)
        try:
            assert entered.wait(timeout=10)
            second = pool.submit(_send, client, api_key_header)
            refused = second.result(timeout=10)
        finally:
            release.set()
        served = first.result(timeout=10)

    assert served.status_code == 200
    assert refused.status_code == 429
    assert _reserved(db_session_factory) == 0


def test_a_refund_whose_commit_fails_is_refunded_again_and_not_charged(
    client: TestClient,
    relay: FakeRelay,
    probe: ModuleType,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    relay.status_code, relay.usage_trailer = 400, None
    refund = budgets.refund_reservation
    calls: list[object] = []

    async def failing_once(*args: Any, **kwargs: Any) -> None:
        calls.append(args)
        if len(calls) == 1:
            msg = "the refund's database went away"
            raise RuntimeError(msg)
        await refund(*args, **kwargs)

    monkeypatch.setattr(tinfoil, "refund_reservation", failing_once)

    _send(client, api_key_header)

    [row] = _rows(db_session_factory)
    assert len(calls) == 2
    assert row.cost is None
    assert probe.LEDGER == []
    assert _reserved(db_session_factory) == 0


@pytest.mark.parametrize("outcome", ["usage", "answer lost"])
def test_a_charge_does_not_depend_on_its_usage_row_being_written(
    client: TestClient,
    relay: FakeRelay,
    probe: ModuleType,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    outcome: str,
) -> None:
    class FailingWriter:
        async def put(self, row: object) -> None:
            msg = "the usage writer is gone"
            raise RuntimeError(msg)

    if outcome == "answer lost":
        relay.crash = TinfoilAnswerLostError("inference.tinfoil.sh sent no response", enclave=ENCLAVE_EVIDENCE)
    client.app.dependency_overrides[get_log_writer] = FailingWriter  # type: ignore[attr-defined]
    try:
        response = _send(client, api_key_header)
    finally:
        client.app.dependency_overrides.pop(get_log_writer, None)  # type: ignore[attr-defined]

    [charge] = _charges(probe)
    assert response.status_code == (200 if outcome == "usage" else 504)
    assert charge == COST if outcome == "usage" else charge > COST
    assert _reserved(db_session_factory) == 0
