"""A pass-through request a client dropped after the provider answered still settles on PostgreSQL.

The settle claims the reservation's ledger row and commits the spend with that claim,
so an interrupted settlement is not a smaller charge: it is a reservation left active,
which the TTL sweep later reclaims while the spend is never recorded. A settle that
fails after it has written leaves the session needing a rollback too, and without one
its own fallback write raises ``PendingRollbackError`` instead of settling anything.

The probe overlay stands in for the provider fleet and the billing ledger, so these
requests are deployment-paid and owe a wallet charge. The probe writes its charge as a
row on the request's session, so a charge the request's transaction does not commit is
one the database never shows, which is what a rollback has to be caught by.
"""

import asyncio
import concurrent.futures
import sys
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager, nullcontext
from decimal import Decimal
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from any_llm.types.completion import CreateEmbeddingResponse, Embedding, Usage
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import Session

from gateway.api.routes import _passthrough as _passthrough
from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.models.budgets import BudgetReservation
from gateway.models.usage import UsageLog
from gateway.services.budgets import _ledger as ledger

from .conftest import ALL_KEY_SCOPES, build_test_client

MODULE = "probe_passthrough_disconnect"
# What the probe's charge writes, so the test reads a charge the request committed rather than a list
# its own process kept: a rollback drops the row, whatever the probe still remembers.
LEDGER_TABLE = "probe_pass_through_charges"
PROBE_BOOTSTRAP = """
from decimal import Decimal

from sqlalchemy import text

from gateway.container import Container
from gateway.ports.billing_port import BillingPort
from gateway.ports.model_provider_port import HostedCredential, ModelProviderPort


class Fleet:
    def __init__(self, session):
        del session

    async def resolve_hosted_credential(self, *, organization_id, workspace_id, provider, model):
        if provider != "openai":
            return None
        return HostedCredential(api_key="fleet-key", api_base=None, response_provider="openai")

    async def get_hosted_models(self, *, organization_id):
        return {"openai": None}


class ProbeBilling(BillingPort):
    def __init__(self, session):
        self.session = session

    async def apply_due_credit(self, *, organization_id):
        return None

    async def require_funds_on_deposit(self, *, organization_id, billed, tools, actor_user_id, api_key_id=None):
        return None

    async def has_funds_on_deposit(self, *, organization_id, billed, tools, actor_user_id):
        return True

    async def concurrency_limit(self, *, organization_id, billed, actor_user_id):
        return None

    async def hold(self, *, organization_id, amount, hold_id):
        raise AssertionError("no holds on the pass-through path")

    async def hold_for_call(self, *, organization_id, amount, billed, actor_user_id, api_key_id, lasts, hold_id):
        # This probe funds a call without holding anything, as a deployment whose billing
        # adapter places no hold does: the case this fix is about is the reservation and the charge.
        return Decimal("0")

    async def release_hold(self, *, organization_id, amount, hold_id):
        raise AssertionError("no holds on the pass-through path")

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
    ):
        await self.session.execute(
            text(
                "INSERT INTO probe_pass_through_charges (organization_id, amount, description) "
                "VALUES (:organization_id, :amount, :description)"
            ),
            {"organization_id": str(organization_id), "amount": Decimal(amount), "description": description},
        )


def register(container: Container) -> None:
    container.bind(ModelProviderPort, Fleet)
    container.bind(BillingPort, ProbeBilling)
"""

MASTER = {API_KEY_HEADER: "Bearer test-master-key"}
USAGE = Usage(prompt_tokens=15, total_tokens=15)
# $1,000 per million tokens, so what this request reports costs $0.015. It is reserved at
# the same rate from the prompt's length (about two tokens of "hi"), which is $0.001, and
# that estimate is what a settle that never wrote can still owe.
COST = Decimal("0.015")
HELD = Decimal("0.001")
USER_ID = "dropped"


@pytest.fixture(autouse=True)
def _no_ambient_provider_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """A developer's own shell key would credential the ladder and skip the fleet."""
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def fleet(
    postgres_url: str, clean_database: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[tuple[TestClient, ModuleType]]:
    (tmp_path / f"{MODULE}.py").write_text(PROBE_BOOTSTRAP)
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop(MODULE, None)
    _create_ledger_table(postgres_url)
    config = GatewayConfig(
        database_url=postgres_url,
        master_key="test-master-key",
        auto_migrate=False,
        require_pricing=False,
        model_discovery=False,
        providers={"anthropic": {"api_key": "sk-ant"}},
        bootstrap=f"{MODULE}:register",
    )
    try:
        for client in build_test_client(config):
            yield client, sys.modules[MODULE]
    finally:
        sys.modules.pop(MODULE, None)
        _drop_ledger_table(postgres_url)


def _create_ledger_table(postgres_url: str) -> None:
    """Create the probe's charge table in its own transaction."""
    engine = create_engine(postgres_url)
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    f"CREATE TABLE {LEDGER_TABLE} ("
                    "id BIGSERIAL PRIMARY KEY, "
                    "organization_id TEXT NOT NULL, "
                    "amount NUMERIC(18, 6) NOT NULL, "
                    "description TEXT)"
                )
            )
    finally:
        engine.dispose()


def _drop_ledger_table(postgres_url: str) -> None:
    """The worker's database is shared, and the schema parity test reads every table in it."""
    engine = create_engine(postgres_url)
    try:
        with engine.begin() as conn:
            conn.execute(text(f"DROP TABLE IF EXISTS {LEDGER_TABLE}"))
    finally:
        engine.dispose()


def _price(client: TestClient) -> None:
    response = client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "openai:text-embedding-3-small",
            "input_price_per_million": 1000.0,
            "output_price_per_million": 0.0,
        },
        headers=MASTER,
    )
    assert response.status_code == 200, response.text


def _key(client: TestClient) -> dict[str, Any]:
    budget = client.post(f"{API_ROOT}/budgets", json={"max_budget": 100.0}, headers=MASTER)
    assert budget.status_code == 200, budget.text
    user = client.post(
        f"{API_ROOT}/users", json={"user_id": USER_ID, "budget_id": budget.json()["budget_id"]}, headers=MASTER
    )
    assert user.status_code == 200, user.text
    created = client.post(
        f"{API_ROOT}/keys", json={"scopes": ALL_KEY_SCOPES, "key_name": USER_ID, "user_id": USER_ID}, headers=MASTER
    )
    assert created.status_code == 200, created.text
    key: dict[str, Any] = created.json()
    return key


def _embed(client: TestClient, key: dict[str, Any], *, request: "_Request | None" = None) -> Any:
    """Post one embeddings request on the fleet's credential."""
    embedded = CreateEmbeddingResponse(
        data=[Embedding(embedding=[0.1], index=0, object="embedding")],
        model="text-embedding-3-small",
        object="list",
        usage=USAGE,
    )

    async def answering(**_kwargs: Any) -> CreateEmbeddingResponse:
        if request is not None:
            request.remember()
        return embedded

    with patch("gateway.api.routes.embeddings.aembedding", new=AsyncMock(side_effect=answering)):
        return client.post(
            f"{API_ROOT}/embeddings",
            json={"model": "openai:text-embedding-3-small", "input": "hi"},
            headers={API_KEY_HEADER: f"Bearer {key['key']}"},
        )


def _budget(client: TestClient) -> tuple[float, float]:
    """The user's spend and what it still holds, as its budget row records them."""
    user = client.get(f"{API_ROOT}/users/{USER_ID}", headers=MASTER).json()
    return user["spend"], user["reserved"]


def _reservation_status(make_session: Callable[[], Session]) -> str:
    with make_session() as db:
        (status,) = db.scalars(select(BudgetReservation.status).where(BudgetReservation.user_id == USER_ID))
        return str(status)


def _usage_statuses(make_session: Callable[[], Session]) -> list[str]:
    with make_session() as db:
        return list(db.scalars(select(UsageLog.status).where(UsageLog.user_id == USER_ID)))


def _charges(make_session: Callable[[], Session]) -> list[Decimal]:
    """What the database holds of the probe's charges, so one its transaction dropped is gone."""
    with make_session() as db:
        return [Decimal(str(amount)) for amount in db.execute(text(f"SELECT amount FROM {LEDGER_TABLE}")).scalars()]


class _Request:
    """Tracks the task that runs the request, so a drop cancels it the way a hung-up client does.

    The settle runs as a task of its own, so the test cannot take that task off a frame
    while it is inside it. The request's own task is saved by the ``aembedding`` call the
    scaffold makes first, which is not the settle's.
    """

    def __init__(self) -> None:
        self.task: asyncio.Task[Any] | None = None

    def remember(self) -> None:
        self.task = asyncio.current_task()

    def cancel(self) -> None:
        assert self.task is not None
        self.task.cancel()


class _Drop:
    """What the request's first settle does once it has run for a while: it is cancelled, or it fails.

    The settle is left to start on its own task before anything is done to it, so the
    hook never runs on the caller's.
    """

    def __init__(self, request: _Request, becomes: Exception | None, session: Any) -> None:
        self._request = request
        self._becomes = becomes
        self._session = session
        self.reached = asyncio.Event()
        self.dropped = False

    async def __call__(self) -> None:
        self.reached.set()
        self.dropped = True
        if self._becomes is not None:
            raise self._becomes
        # The claim is written and uncommitted, and this write is open while the drop lands, so
        # the session is mid-statement exactly as a flushed claim leaves it.
        await self._session.execute(text("SELECT pg_sleep(0.05)"))
        self._request.cancel()


@contextmanager
def _dropped_at_the_claim(request: _Request, becomes: Exception | None) -> Iterator[_Drop]:
    """Make the request's settle stop after it has written its claim, then settle normally.

    The hook wraps the ledger's claim, which the settle runs before it writes the spend,
    so what it interrupts is a real settle with a real write already on the session.
    """
    original = ledger.try_terminate
    drop = _Drop(request, becomes, session=None)

    async def terminating(db: Any, reservation_id: str | None, status: Any) -> bool:
        claimed = await original(db, reservation_id, status)
        if claimed and not drop.dropped:
            drop._session = db
            await drop()
        return claimed

    with patch.object(ledger, "try_terminate", terminating):
        yield drop


def test_a_drop_during_the_settle_still_records_the_spend(
    fleet: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    """A hang-up at the claim settles the reservation instead of leaving it for the sweep."""
    client, _probe = fleet
    _price(client)
    key = _key(client)
    request = _Request()

    with (
        _dropped_at_the_claim(request, None) as drop,
        pytest.raises((asyncio.CancelledError, concurrent.futures.CancelledError)),
    ):
        _embed(client, key, request=request)

    assert drop.reached.is_set()
    spend, reserved = _budget(client)
    # The interruption is no smaller a charge: the settle finished and committed what it priced.
    assert reserved == pytest.approx(0.0)
    assert spend == pytest.approx(float(COST))
    assert _reservation_status(db_session_factory) == "settled"
    # The charge landed in the commit the settlement made, so a dropped request is not free.
    assert _charges(db_session_factory) == [COST]


def test_a_settle_that_fails_after_its_claim_rolls_back_and_still_charges(
    fleet: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    """A database error after the claim leaves the session unusable, and the fallback must recover it."""
    client, _probe = fleet
    _price(client)
    key = _key(client)
    request = _Request()

    with _dropped_at_the_claim(request, RuntimeError("the settlement row is gone")) as drop:
        response = _embed(client, key, request=request)

    assert drop.reached.is_set()
    # The answer was served, settled on the fallback and paid for, so it is answered rather than
    # failed: a 502 would charge the caller for an answer it never got.
    assert response.status_code == 200, response.text
    spend, reserved = _budget(client)
    # The request was settled despite the failed settle. It was priced, so the fallback records the
    # price rather than the smaller estimate, and the rollback it needed must not cost the
    # organization the charge it rewrote afterwards.
    assert reserved == pytest.approx(0.0)
    assert spend == pytest.approx(float(COST))
    assert _reservation_status(db_session_factory) == "settled"
    assert _usage_statuses(db_session_factory) == ["success"]
    assert _charges(db_session_factory) == [COST]


@pytest.mark.parametrize("cancel_at", ["lookup", "refund", "both"])
def test_cancellation_during_hosted_model_refusal_releases_the_reservation(
    fleet: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session], cancel_at: str
) -> None:
    client, probe = fleet
    _price(client)
    key = _key(client)
    request = _Request()

    async def listing(**_kwargs: Any) -> dict[str, frozenset[str]]:
        request.remember()
        if cancel_at in {"lookup", "both"}:
            raise asyncio.CancelledError
        return {"openai": frozenset({"gpt-4o"})}

    with (
        patch.object(probe.Fleet, "resolve_hosted_credential", return_value=None),
        patch.object(probe.Fleet, "get_hosted_models", side_effect=listing) as listed,
        _dropped_at_the_claim(request, None) if cancel_at != "lookup" else nullcontext() as drop,
        pytest.raises((asyncio.CancelledError, concurrent.futures.CancelledError)),
    ):
        _embed(client, key)

    listed.assert_awaited_once()
    if drop is not None:
        assert drop.reached.is_set()
    assert _reservation_status(db_session_factory) == "released"
    assert _budget(client) == (0, 0)
    assert _charges(db_session_factory) == []


def test_failed_hosted_model_listing_preserves_the_missing_credential_error(
    fleet: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    client, probe = fleet
    _price(client)
    key = _key(client)

    with (
        patch.object(probe.Fleet, "resolve_hosted_credential", return_value=None),
        patch.object(probe.Fleet, "get_hosted_models", side_effect=RuntimeError("listing failed")) as listing,
    ):
        response = _embed(client, key)

    listing.assert_awaited_once()
    assert response.status_code == 424, response.text
    assert response.headers["Otari-Error-Code"] == "provider_not_configured"
    assert "No credential is configured for provider 'openai'" in response.json()["detail"]
    assert _reservation_status(db_session_factory) == "released"
    assert _budget(client) == (0, 0)
