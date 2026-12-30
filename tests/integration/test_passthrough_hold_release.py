"""A pass-through request that ends, wherever it ends, holds nothing and was charged once if it was served.

A reservation is taken before the provider is called, and a deployment-paid call holds its estimate on the
organization's funds too. Between those and the call the request still reads the database several times, and during any
of them its task can be cancelled, as an ingestion job's time limit or a forced stop does, or the database can fail.
The user row, the scoped ceilings and the organization's hold are all read back, because each is released by a write
of its own.
"""

import asyncio
import concurrent.futures
import contextlib
import sys
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from any_llm.types.audio import Transcription
from any_llm.types.completion import CreateEmbeddingResponse, Embedding, Usage
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine, select, text
from sqlalchemy.exc import DBAPIError, OperationalError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from gateway.api.routes import _passthrough
from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.models.budgets import RESERVATION_ACTIVE, BudgetReservation, ScopedBudget
from gateway.models.tenancy import Organization
from gateway.models.users import User
from gateway.services.budgets import _ledger as ledger
from gateway.services.budgets import increase_reservation, refund_reservation, reserve_budget

from .conftest import ALL_KEY_SCOPES, app_for, build_test_client
from .test_passthrough_disconnect import PROBE_BOOTSTRAP

MODULE = "probe_passthrough_hold_release"
HOLDING_BOOTSTRAP = (
    PROBE_BOOTSTRAP
    + """

class HoldingBilling(ProbeBilling):
    async def hold_for_call(self, *, organization_id, amount, billed, actor_user_id, api_key_id, lasts, hold_id):
        await self.session.execute(
            text("INSERT INTO probe_holds (hold_id, amount) VALUES (:hold_id, :amount)"),
            {"hold_id": hold_id, "amount": str(amount)},
        )
        return amount

    async def release_hold(self, *, organization_id, amount, hold_id):
        await self.session.execute(text("DELETE FROM probe_holds WHERE hold_id = :hold_id"), {"hold_id": hold_id})

    async def charge(self, *, organization_id, amount, idempotency_key=None, **_kwargs):
        await self.session.execute(
            text("INSERT INTO probe_charges (charge_key, amount) VALUES (:charge_key, :amount)"),
            {"charge_key": idempotency_key, "amount": str(amount)},
        )


def register_holding(container: Container) -> None:
    container.bind(ModelProviderPort, Fleet)
    container.bind(BillingPort, HoldingBilling)
"""
)
TABLES = {"probe_holds": "hold_id", "probe_charges": "charge_key"}

MASTER = {API_KEY_HEADER: "Bearer test-master-key"}
USER_ID = "holder"
# The test client raises the one or the other.
CANCELLED = (asyncio.CancelledError, concurrent.futures.CancelledError)
# 15 tokens at $1,000 per million.
COST = Decimal("0.015")


@pytest.fixture(autouse=True)
def _no_ambient_provider_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)


class Gateway:
    def __init__(self, client: TestClient, engine: Engine) -> None:
        self.client = client
        self.engine = engine
        self.answered = 0
        self._key = ""

    def set_up(self) -> None:
        for model in ("text-embedding-3-small", "whisper-1"):
            self._post("pricing", model_key=f"openai:{model}", input_price_per_million=1000, output_price_per_million=0)
        # The deployment's own rate is charged, so the hold grows once the request is known to run on its credential.
        self._post(
            "organizations/me/pricing",
            model_key="openai:text-embedding-3-small",
            input_price_per_million=400,
            output_price_per_million=0,
        )
        with self.engine.begin() as conn:
            # As the organization's own write, which prices no deployment-paid call.
            conn.execute(text("UPDATE organization_model_pricing SET origin = 'api'"))
        budget_id = self._post("budgets", max_budget=100.0)["budget_id"]
        self._post("users", user_id=USER_ID, budget_id=budget_id)
        key = self._post("keys", scopes=ALL_KEY_SCOPES, key_name=USER_ID, user_id=USER_ID)
        self._key = key["key"]
        # Two ceilings, since the first is committed before the second is asked.
        self._post("scoped-budgets", scope_type="api_token", scope_id=key["id"], budget_id=budget_id)
        with Session(self.engine) as db:
            organization = str(db.scalars(select(Organization)).one().id)
        self._post("scoped-budgets", scope_type="organization", scope_id=organization, budget_id=budget_id)

    def _post(self, path: str, **body: Any) -> dict[str, Any]:
        response = self.client.post(f"{API_ROOT}/{path}", json=body, headers=MASTER)
        assert response.status_code in (200, 201), response.text
        created: dict[str, Any] = response.json()
        return created

    def embed(self) -> Any:
        async def answer(**_kwargs: Any) -> CreateEmbeddingResponse:
            self.answered += 1
            return CreateEmbeddingResponse(
                data=[Embedding(embedding=[0.1], index=0, object="embedding")],
                model="text-embedding-3-small",
                object="list",
                usage=Usage(prompt_tokens=15, total_tokens=15),
            )

        with patch("gateway.api.routes.embeddings.aembedding", new=AsyncMock(side_effect=answer)):
            return self.client.post(
                f"{API_ROOT}/embeddings",
                json={"model": "openai:text-embedding-3-small", "input": "hi"},
                headers={API_KEY_HEADER: f"Bearer {self._key}"},
            )

    def transcribe(self) -> Any:
        """The route that reserves before it knows which provider serves the model."""

        async def answer(**_kwargs: Any) -> Transcription:
            self.answered += 1
            return Transcription(text="hi", logprobs=None)

        with patch("gateway.api.routes.audio.atranscription", new=AsyncMock(side_effect=answer)):
            return self.client.post(
                f"{API_ROOT}/audio/transcriptions",
                files={"file": ("a.wav", b"RIFF", "audio/wav")},
                data={"model": "openai:whisper-1"},
                headers={API_KEY_HEADER: f"Bearer {self._key}"},
            )

    def held(self) -> dict[str, Any]:
        """Everything still claimed, by where it is claimed; empty when nothing is."""
        with Session(self.engine) as db:
            user = db.scalars(select(User).where(User.user_id == USER_ID)).one()
            claims: dict[str, tuple[Any, ...]] = {
                ceiling.scope_type: (ceiling.reserved_spend, ceiling.reserved_tokens, ceiling.reserved_requests)
                for ceiling in db.scalars(select(ScopedBudget))
            }
            claims |= {
                "user": (user.reserved, user.reserved_tokens, user.reserved_requests),
                "ledger": tuple(
                    db.scalars(select(BudgetReservation.id).where(BudgetReservation.status == RESERVATION_ACTIVE))
                ),
                "funds": tuple(db.execute(text("SELECT hold_id FROM probe_holds")).scalars()),
            }
        return {where: claim for where, claim in claims.items() if any(claim)}

    def spent(self) -> tuple[Decimal, Decimal, list[Decimal]]:
        with Session(self.engine) as db:
            return (
                db.scalars(select(User.spend).where(User.user_id == USER_ID)).one(),
                db.scalars(select(ScopedBudget.current_spend).distinct()).one(),
                [Decimal(amount) for amount in db.execute(text("SELECT amount FROM probe_charges")).scalars()],
            )


@pytest.fixture(params=["postgresql", "sqlite"])
def gateway(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[Gateway]:
    (tmp_path / f"{MODULE}.py").write_text(HOLDING_BOOTSTRAP)
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop(MODULE, None)
    on_sqlite = request.param == "sqlite"
    if on_sqlite:
        url = f"sqlite:///{tmp_path / 'gateway.db'}"
    else:
        request.getfixturevalue("clean_database")
        url = request.getfixturevalue("postgres_url")
    config = GatewayConfig(
        database_url=url,
        master_key="test-master-key",
        auto_migrate=on_sqlite,
        require_pricing=False,
        model_discovery=False,
        providers={"anthropic": {"api_key": "sk-ant"}},
        bootstrap=f"{MODULE}:register_holding",
    )
    engine = create_engine(url)
    with contextlib.closing(_booted(config) if on_sqlite else build_test_client(config)) as clients:
        client = next(clients)
        with engine.begin() as conn:
            for table, key in TABLES.items():
                conn.execute(text(f"CREATE TABLE {table} ({key} TEXT PRIMARY KEY, amount TEXT NOT NULL)"))
        try:
            made = Gateway(client, engine)
            made.set_up()
            yield made
        finally:
            with engine.begin() as conn:
                for table in TABLES:
                    conn.execute(text(f"DROP TABLE {table}"))
            engine.dispose()
            sys.modules.pop(MODULE, None)


def _booted(config: GatewayConfig) -> Generator[TestClient]:
    """On the app's own engine, which sets up SQLite's transactions as a deployment has them."""
    app = app_for(config)
    app.dependency_overrides = {}
    with TestClient(app) as client:
        yield client


class Interruption:
    """What ends the request early: its own task is cancelled, or one of its database calls fails."""

    def __init__(self) -> None:
        self.session: AsyncSession | None = None
        self.landed = False
        self.steps: list[str] = []
        self._task: asyncio.Task[Any] | None = None

    def watch(self, session: AsyncSession) -> None:
        if self._task is None:
            self._task, self.session = asyncio.current_task(), session

    def cancel(self) -> None:
        assert self._task is not None
        self._task.cancel()


@contextmanager
def _watched() -> Iterator[Interruption]:
    """Find the request's task and session at the last read before it reserves."""
    interruption = Interruption()
    # Whatever stands there now, which a test may have replaced.
    original = vars(_passthrough)["resolve_request_allowlist"]

    async def reading(db: AsyncSession, api_key: Any) -> Any:
        interruption.watch(db)
        return await original(db, api_key)

    with patch.object(_passthrough, "resolve_request_allowlist", reading):
        yield interruption


@contextmanager
def _interrupted_at_step(step: int | None, how: str) -> Iterator[Interruption]:
    """Interrupt the request at its ``step``-th database call, counted from just before it reserves.

    ``None`` lets it finish. A cancellation comes ``before`` the statement is sent, ``during`` it, or ``after`` it
    landed, which hides the answer from an unshielded caller. ``failure`` makes the call fail with nothing landed, and
    ``refused`` does as a connection the database refuses, which the driver raises as it is.
    """

    def counted(name: str) -> Any:
        original = getattr(AsyncSession, name)

        async def call(self: AsyncSession, *args: Any, **kwargs: Any) -> Any:
            if self is not interruption.session or interruption.landed:
                return await original(self, *args, **kwargs)
            interruption.steps.append(" ".join([name, *(str(arg) for arg in args[:1])]))
            if len(interruption.steps) != step:
                return await original(self, *args, **kwargs)
            interruption.landed = True
            if how == "refused":
                await self.rollback()
                raise ConnectionRefusedError
            if how == "failure":
                if name == "commit":
                    await self.rollback()
                    raise OperationalError("COMMIT", {}, Exception("down"))
                await self.execute(text("SELECT 1 FROM no_such_table"))
            if how == "during":
                asyncio.get_running_loop().call_soon(interruption.cancel)
                return await original(self, *args, **kwargs)
            if how == "before":
                interruption.cancel()
                # Where the cancellation is raised, when the work in hand is not shielded from it.
                await asyncio.sleep(0)
            result = await original(self, *args, **kwargs)
            if how == "after":
                interruption.cancel()
                await asyncio.sleep(0)
            return result

        return patch.object(AsyncSession, name, call)

    with _watched() as interruption, counted("execute"), counted("commit"):
        yield interruption


def _held_after_each(
    gateway: Gateway, send: Callable[[], Any], how: str, *, until_answered: bool = False
) -> list[tuple[str, Any]]:
    """Each of the request's database calls where the interruption left something held, or a cancelled request was
    answered. ``until_answered`` stops at the first call that comes after the provider answered.
    """
    # The first request fills caches, which later ones then do not query for.
    send()
    held = gateway.held()
    with _interrupted_at_step(None, how) as finished:
        send()
    assert gateway.held() == held
    assert finished.steps

    left: list[tuple[str, Any]] = []
    answered = gateway.answered
    for step in range(1, len(finished.steps) + 1):
        cancelled = False
        with _interrupted_at_step(step, how) as interruption:
            try:
                answer = send()
            except CANCELLED:
                cancelled = True
            except (DBAPIError, ConnectionRefusedError):
                assert how in ("failure", "refused")
        assert interruption.steps[:step] == finished.steps[:step]
        if until_answered and gateway.answered > answered:
            break
        if how not in ("failure", "refused") and not cancelled:
            left.append((interruption.steps[-1], answer.status_code))
        if (now := gateway.held()) != held:
            left.append((interruption.steps[-1], now))
            held = now
    return left


@pytest.mark.parametrize("how", ["before", "during", "after"])
@pytest.mark.parametrize("route", ["embed", "transcribe"])
def test_a_request_cancelled_at_any_database_call_holds_nothing_and_pays_for_what_was_served(
    gateway: Gateway, route: str, how: str
) -> None:
    grown = AsyncMock(side_effect=ledger.grow)
    with patch.object(ledger, "grow", grown):
        assert _held_after_each(gateway, getattr(gateway, route), how) == []

    assert gateway.held() == {}
    # Both the cancellations before the provider answered and those while its answer was settled.
    assert gateway.answered > 2
    charges = [COST] * gateway.answered if route == "embed" else []
    assert gateway.spent() == (sum(charges), sum(charges), charges)
    assert grown.await_count == 0 or route == "embed"
    assert grown.await_count > 0 or route == "transcribe"


@pytest.mark.parametrize("how", ["failure", "refused"])
@pytest.mark.parametrize("route", ["embed", "transcribe"])
def test_a_database_failure_at_any_call_before_the_provider_is_asked_leaves_nothing_held(
    gateway: Gateway, route: str, how: str
) -> None:
    assert _held_after_each(gateway, getattr(gateway, route), how, until_answered=True) == []


@pytest.fixture(params=[ConnectionRefusedError, TimeoutError])
def no_connection_for_the_row(request: pytest.FixtureRequest, gateway: Gateway) -> Generator[AsyncMock]:
    """A request that holds on ceilings alone goes on without its ledger row."""
    _hold_on_ceilings_alone(gateway)
    with patch.object(ledger, "record", AsyncMock(side_effect=request.param)) as record:
        yield record


def test_a_request_served_with_no_connection_for_its_ledger_row_holds_nothing_afterwards(
    gateway: Gateway, no_connection_for_the_row: AsyncMock
) -> None:
    assert gateway.embed().status_code == 200

    assert no_connection_for_the_row.await_count == 1
    assert gateway.held() == {}
    assert gateway.answered == 1


def test_a_request_refused_with_no_connection_for_its_ledger_row_holds_nothing_afterwards(
    gateway: Gateway, no_connection_for_the_row: AsyncMock
) -> None:
    with _refused_after_reserving() as send:
        assert send(gateway).status_code == 403

    assert no_connection_for_the_row.await_count == 1
    assert gateway.held() == {}
    assert gateway.answered == 0


@pytest.mark.parametrize("how", ["before", "during", "after", "failure", "refused"])
def test_a_request_cut_short_with_no_connection_for_its_ledger_row_holds_nothing_afterwards(
    gateway: Gateway, no_connection_for_the_row: AsyncMock, how: str
) -> None:
    assert _held_after_each(gateway, gateway.embed, how, until_answered=True) == []
    # Requests cut short before they asked for the row add none.
    assert no_connection_for_the_row.await_count > 3


def test_a_request_cancelled_while_a_failure_gives_its_holds_back_ends_cancelled(gateway: Gateway) -> None:
    given_back = 0

    async def failing(*_args: Any, **_kwargs: Any) -> None:
        raise OperationalError("SELECT", {}, Exception("down"))

    async def cancelled(db: AsyncSession, reservation: Any) -> None:
        nonlocal given_back
        given_back += 1
        interruption.cancel()
        await refund_reservation(db, reservation)

    with (
        _watched() as interruption,
        patch.object(_passthrough, "resolve_model_pricing", failing),
        patch.object(_passthrough, "refund_reservation", cancelled),
        pytest.raises(CANCELLED),
    ):
        gateway.transcribe()

    assert given_back == 1
    assert gateway.held() == {}


@pytest.mark.parametrize("cancelled", [False, True], ids=["alone", "cancelled"])
@pytest.mark.parametrize("refusal", ["model not allowed", "endpoint not supported"])
def test_a_refusal_whose_refund_fails_raises_that_failure_unless_it_was_cancelled(
    gateway: Gateway, refusal: str, cancelled: bool
) -> None:
    refunds = 0

    async def failing_once(db: AsyncSession, reservation: Any) -> None:
        nonlocal refunds
        refunds += 1
        if refunds == 1:
            if cancelled:
                interruption.cancel()
            await db.execute(text("SELECT 1 FROM no_such_table"))
        await refund_reservation(db, reservation)

    unsupported = patch.object(_passthrough, "provider_supports", lambda *_args: False)
    with (
        _refused_after_reserving() if refusal == "model not allowed" else unsupported,
        _watched() as interruption,
        patch.object(_passthrough, "refund_reservation", failing_once),
        pytest.raises(CANCELLED if cancelled else DBAPIError),
    ):
        gateway.embed()

    assert refunds == 2
    assert gateway.held() == {}
    assert gateway.answered == 0


def test_a_funding_hold_that_fails_is_answered_though_its_rollback_fails_too(gateway: Gateway) -> None:
    gateway.embed()
    with _interrupted_at_step(None, "failure") as finished:
        gateway.embed()
    placing = next(i for i, step in enumerate(finished.steps, 1) if "probe_holds" in step)
    answered = gateway.answered
    failed = 0
    rollback = AsyncSession.rollback

    async def failing(db: AsyncSession) -> None:
        nonlocal failed
        await rollback(db)
        if db is interruption.session and interruption.landed and not failed:
            failed += 1
            raise OperationalError("ROLLBACK", {}, Exception("down"))

    with _interrupted_at_step(placing, "failure") as interruption, patch.object(AsyncSession, "rollback", failing):
        assert gateway.embed().status_code == 503

    assert failed == 1
    assert gateway.held() == {}
    assert gateway.answered == answered


def _calls_left_holding(how: str, *, ledgered: bool = False) -> list[str]:
    """The commit of a release may have landed though it reported failure. Without a ledger row to tell, it is not
    repeated, since a second release would take what another request holds.
    """
    return ["commit"] if how == "failure" and not ledgered else []


@pytest.mark.parametrize("ledgered", [True, False], ids=["ledgered", "unledgered"])
@pytest.mark.parametrize("route", ["embed", "transcribe"])
@pytest.mark.parametrize("read", ["resolve_request_allowlist", "serve_on_hosted_provider", "resolve_model_pricing"])
def test_a_read_that_fails_after_the_reservation_gives_the_holds_back(
    gateway: Gateway, read: str, route: str, ledgered: bool
) -> None:
    original = vars(_passthrough)[read]
    reserved_on: AsyncSession | None = None
    failed = False
    if not ledgered:
        _hold_on_ceilings_alone(gateway)

    async def reserving(db: AsyncSession, *args: Any, **kwargs: Any) -> Any:
        nonlocal reserved_on
        handle = await reserve_budget(db, *args, **kwargs)
        reserved_on = db
        return handle

    async def failing(*args: Any, **kwargs: Any) -> Any:
        nonlocal failed
        if reserved_on is not None and not failed:
            failed = True
            await reserved_on.execute(text("SELECT 1 FROM no_such_table"))
        return await original(*args, **kwargs)

    # A hosted lookup is a port's, so its failure is answered rather than raised.
    answered = read == "serve_on_hosted_provider"
    with (
        patch.object(_passthrough, "reserve_budget", reserving),
        patch.object(_passthrough, read, failing),
        contextlib.nullcontext() if ledgered else _no_ledger_row(),
        contextlib.nullcontext() if answered else pytest.raises(DBAPIError, match="no_such_table"),
    ):
        response = getattr(gateway, route)()
        assert response.status_code == 502

    assert failed
    assert gateway.held() == {}
    assert gateway.answered == 0


def _hold_on_ceilings_alone(gateway: Gateway) -> None:
    """A user with no budget holds on the ceilings alone, which is served without its ledger row."""
    with gateway.engine.begin() as conn:
        conn.execute(text("UPDATE users SET budget_id = NULL"))


def _no_ledger_row() -> Any:
    return patch.object(ledger, "record", AsyncMock(side_effect=OperationalError("INSERT", {}, Exception("down"))))


@contextmanager
def _refused_after_reserving() -> Iterator[Callable[[Gateway], Any]]:
    """The key loses the model between the two reads of what it may call, the second of which follows the hold."""
    reads = 0

    async def narrowed(*_args: Any) -> list[str] | None:
        nonlocal reads
        reads += 1
        return [] if reads % 2 == 0 else None

    def send(gateway: Gateway) -> Any:
        nonlocal reads
        reads = 0
        return gateway.embed()

    with patch.object(_passthrough, "resolve_request_allowlist", narrowed):
        yield send


@pytest.mark.parametrize("how", ["before", "during", "after", "failure"])
@pytest.mark.parametrize("ledgered", [True, False], ids=["ledgered", "unledgered"])
def test_a_refused_request_releases_its_hold_exactly_once(gateway: Gateway, ledgered: bool, how: str) -> None:
    """Without a ledger row a second release would take what another request holds."""
    if not ledgered:
        _hold_on_ceilings_alone(gateway)
    with gateway.engine.begin() as conn:
        conn.execute(text("UPDATE scoped_budgets SET reserved_spend = 5, reserved_requests = 5"))
    others = (Decimal(5), 0, 5)

    with (
        contextlib.nullcontext() if ledgered else _no_ledger_row(),
        _refused_after_reserving() as send,
    ):
        assert send(gateway).status_code == 403
        left = _held_after_each(gateway, lambda: send(gateway), how)

    assert [call for call, _ in left] == _calls_left_holding(how, ledgered=ledgered)
    if not left:
        assert gateway.held() == {"api_token": others, "organization": others}
    assert gateway.answered == 0


@pytest.mark.parametrize("how", ["before", "during", "after", "failure"])
@pytest.mark.parametrize("refused_by", ["user", "organization"])
def test_a_reservation_that_is_refused_keeps_nothing_and_does_not_hide_a_cancellation(
    gateway: Gateway, refused_by: str, how: str
) -> None:
    """The ceilings are asked before the user's own budget, so each refusal finds some of them held."""
    with gateway.engine.begin() as conn:
        full = (
            "UPDATE users SET spend = 100"
            if refused_by == "user"
            else "UPDATE scoped_budgets SET current_spend = 100 WHERE scope_type = 'organization'"
        )
        conn.execute(text(full))
    assert gateway.embed().status_code == 403

    left = _held_after_each(gateway, gateway.embed, how)

    assert [call for call, _ in left] == _calls_left_holding(how)
    assert gateway.answered == 0


@pytest.mark.parametrize("how", ["before", "during", "after", "failure"])
def test_a_top_up_that_is_refused_keeps_nothing_and_does_not_hide_a_cancellation(gateway: Gateway, how: str) -> None:
    """The deployment's own rate asks for more than the first hold, and only the last ceiling lacks the room."""
    grown = 0

    def fill() -> None:
        with gateway.engine.begin() as conn:
            # As much as is left once this request's own hold is counted.
            conn.execute(
                text("UPDATE scoped_budgets SET current_spend = 100 - reserved_spend WHERE scope_type = 'organization'")
            )

    async def growing(db: AsyncSession, reservation: Any, **kwargs: Any) -> None:
        nonlocal grown
        grown += 1
        # Off the loop, where a worker that holds SQLite's one write lock has to run to commit and let it go.
        await asyncio.to_thread(fill)
        await increase_reservation(db, reservation, **kwargs)

    def send() -> Any:
        with gateway.engine.begin() as conn:
            conn.execute(text("UPDATE scoped_budgets SET current_spend = 0"))
        return gateway.embed()

    with patch.object(_passthrough, "increase_reservation", growing):
        assert send().status_code == 403
        left = _held_after_each(gateway, send, how)

    assert [call for call, _ in left] == _calls_left_holding(how)
    assert grown > 2
    assert gateway.answered == 0


@pytest.mark.parametrize("ledgered", [True, False], ids=["ledgered", "unledgered"])
@pytest.mark.parametrize("cancelled", [False, True], ids=["alone", "cancelled"])
def test_the_organizations_hold_is_released_though_the_first_commit_of_its_release_fails(
    gateway: Gateway, ledgered: bool, cancelled: bool
) -> None:
    """The call's hold landed and its commit reported failure, so the release is what ends it."""
    if not ledgered:
        _hold_on_ceilings_alone(gateway)
    failed = 0
    request: AsyncSession | None = None
    commit = AsyncSession.commit

    async def unsure(db: AsyncSession) -> bool:
        nonlocal request
        request = db
        await commit(db)
        assert set(gateway.held()) >= {"funds"}
        committing.start()
        return False

    async def failing(db: AsyncSession) -> None:
        nonlocal failed
        if failed or db is not request:
            await commit(db)
            return
        failed += 1
        if cancelled:
            interruption.cancel()
        await db.rollback()
        raise OperationalError("COMMIT", {}, Exception("down"))

    committing = patch.object(AsyncSession, "commit", failing)
    with (
        contextlib.nullcontext() if ledgered else _no_ledger_row(),
        patch.object(_passthrough, "release_session", unsure),
        _watched() as interruption,
    ):
        try:
            with pytest.raises(CANCELLED if cancelled else OperationalError):
                gateway.embed()
        finally:
            committing.stop()

    assert failed == 1
    assert "funds" not in gateway.held()
    # Whether that commit landed is unknown to the request, and only a ledger row makes a second release safe.
    assert ("api_token" in gateway.held()) is not ledgered
    assert gateway.answered == 0


@pytest.mark.parametrize("how", ["before", "during", "after"])
def test_a_cancelled_request_leaves_its_budget_to_the_next_one(gateway: Gateway, how: str) -> None:
    gateway.embed()
    with _interrupted_at_step(None, how) as finished:
        gateway.embed()
    with gateway.engine.begin() as conn:
        # Room for one request more.
        conn.execute(text("UPDATE budgets SET request_limit = 3"))
        conn.execute(text("UPDATE users SET current_requests = 2"))
        conn.execute(text("UPDATE scoped_budgets SET current_requests = 2"))
    held_for_the_call = next(i for i, step in enumerate(finished.steps, 1) if "probe_holds" in step)

    with (
        _interrupted_at_step(held_for_the_call, how),
        pytest.raises(CANCELLED),
    ):
        gateway.embed()

    assert gateway.embed().status_code == 200
    assert gateway.embed().status_code == 403
