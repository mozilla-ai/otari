"""A deployment-paid completion is gated on and charged to its organization's funds, end to end.

A request whose credential ``ModelProviderPort`` served costs the deployment its
upstream bill, so it is admitted only when ``BillingPort`` finds funds and its
settled cost is charged to the organization. A probe overlay binds both ports
here: the fleet serves ``openai`` and nothing else, and the billing probe keeps
a ledger of what landed. It writes on the request session as a port does, and
an entry reaches the ledger only when that session commits, so a charge that is
recorded but never committed shows up as missing. A request on the gateway's
own provider key never reaches the probe at all.
"""

import asyncio
import concurrent.futures
import itertools
import json
import logging
import sys
import uuid
from collections.abc import AsyncIterator, Callable, Generator, Iterator
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from functools import partial
from pathlib import Path
from types import ModuleType
from typing import Any, Literal, cast
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from any_llm.exceptions import BatchNotCompleteError, InvalidRequestError
from any_llm.providers.openai.openai import OpenaiProvider
from any_llm.types.batch import Batch, BatchResult, BatchResultItem
from any_llm.types.completion import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionMessage,
    ChatCompletionMessageFunctionToolCall,
    Choice,
    ChoiceDelta,
    ChunkChoice,
    CompletionUsage,
    CreateEmbeddingResponse,
    Embedding,
    Function,
    Usage,
)
from any_llm.types.files import AsyncFileDownload
from any_llm.types.video import VideoJob
from fastapi import FastAPI, status
from fastapi.testclient import TestClient
from openai.types.batch_request_counts import BatchRequestCounts
from sqlalchemy import select, update
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from gateway.api.deps import get_web_provider_client
from gateway.api.routes import _batch_settlement, _video_settlement
from gateway.api.routes import _pipeline as pipeline
from gateway.api.routes._video_settlement import SETTLE_AFTER, sweep_unsettled_videos
from gateway.core.config import (
    API_KEY_HEADER,
    API_ROOT,
    COST_USD_HEADER,
    PRICING_SOURCE_HEADER,
    REQUEST_ID_HEADER,
    GatewayConfig,
)
from gateway.core.database import release_session
from gateway.core.error_codes import (
    BILLING_URL_HEADER,
    ERROR_CODE_HEADER,
    INSUFFICIENT_FUNDS,
    MODEL_NOT_ALLOWED,
    PRICING_REQUIRED,
    RATE_LIMIT_RULE_HEADER,
    RATE_LIMITED,
)
from gateway.log_config import logger as gateway_logger
from gateway.models.inference import BatchRecord, VideoJobRecord
from gateway.models.money import to_usd
from gateway.models.pricing import API_ORIGIN, OrganizationModelPricing
from gateway.models.routing import RoutingConfig
from gateway.models.tenancy import Organization
from gateway.models.usage import UsageLog
from gateway.ports.billing_port import BilledModel, ToolUse
from gateway.ports.rate_limit_store_port import RateLimitStorePort
from gateway.services.budgets import reconcile_reservation
from gateway.services.inference import DecisionProviderError
from gateway.services.secret_box import generate_secret_key

from .conftest import ALL_KEY_SCOPES, FAKE_SEARCH, build_test_client, price_fake_search

MODULE = "probe_deployment_paid"
PROBE_BOOTSTRAP = """
from decimal import Decimal

from gateway.container import Container
from gateway.ports.billing_port import BillingPort, InsufficientFundsError
from gateway.ports.model_provider_port import HostedCredential, ModelProviderPort

GATES = []  # Every gate call, landed or not.
BILLED = []  # The model each gate and charge was told it pays for.
TOOLS = []  # The gateway-run tool calls each charge was told it pays for.
GATE_TOOLS = []  # The gateway-run tools each gate was told a call may run.
LEDGER = []  # What landed: a session's entries move here when it commits.
PENDING = {}  # Entries written on a session, by its id, until it commits, rolls back or closes.
SESSIONS = []
FUNDS = {"available": Decimal("10")}
FAULTS = set()
LIMIT = {"concurrency": None}
HELD = {"amount": Decimal("0")}  # What is held on the organization's funds now, as committed.
HELD_PENDING = {}  # (hold id, change) pairs written on a session, by its id, until it commits, rolls back or closes.
OPEN = set()  # The ids of the holds open now, as committed.
KEYS = set()  # The idempotency keys charged, as committed.
KEYS_PENDING = {}  # Keys charged on a session, by its id, until it commits, rolls back or closes.
HOLDS = []  # Every hold placed and ended, in order.
FUNDING = {"plan": False}  # A plan pays for each call, so nothing is held for it.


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
        SESSIONS.append(session)

    async def apply_due_credit(self, *, organization_id):
        GATES.append(("apply_due_credit", str(organization_id)))

    async def require_funds_on_deposit(self, *, organization_id, billed, tools, actor_user_id, api_key_id=None):
        GATES.append(("require_funds_on_deposit", str(organization_id)))
        BILLED.append(("gate", billed))
        GATE_TOOLS.append(tools)
        if "funds" in FAULTS:
            raise RuntimeError("billing down")
        if FUNDS["available"] <= 0:
            raise InsufficientFundsError(
                FUNDS["available"], action_url=FUNDS.get("action_url"), reason=FUNDS.get("reason")
            )

    async def has_funds_on_deposit(self, *, organization_id, billed, tools, actor_user_id):
        GATES.append(("has_funds_on_deposit", str(organization_id)))
        GATE_TOOLS.append(tools)
        return FUNDS["available"] > 0

    async def concurrency_limit(self, *, organization_id, billed, actor_user_id):
        return LIMIT["concurrency"]

    def _unheld(self):
        return FUNDS["available"] - HELD["amount"] - sum(change for _, change in HELD_PENDING.get(id(self.session), []))

    def _stage_hold(self, hold_id, amount):
        HELD_PENDING.setdefault(id(self.session), []).append((hold_id, amount))

    def _open(self, hold_id):
        is_open = hold_id in OPEN
        for staged, change in HELD_PENDING.get(id(self.session), []):
            if staged == hold_id:
                is_open = change > 0
        return is_open

    async def hold(self, *, organization_id, amount, hold_id):
        if self._unheld() < amount:
            raise InsufficientFundsError(self._unheld(), reason=FUNDS.get("reason"))
        self._stage_hold(hold_id, amount)
        HOLDS.append(("hold", amount))

    async def hold_for_call(self, *, organization_id, amount, billed, actor_user_id, api_key_id, lasts, hold_id):
        if FUNDING["plan"]:
            return Decimal("0")
        if self._unheld() < amount:
            raise InsufficientFundsError(self._unheld(), reason=FUNDS.get("reason"))
        self._stage_hold(hold_id, amount)
        HOLDS.append(("hold", amount, lasts))
        return amount

    async def release_hold(self, *, organization_id, amount, hold_id):
        # A release of a hold that is not open lands nothing.
        if not self._open(hold_id):
            HOLDS.append(("release", amount, "nothing held"))
            return
        self._stage_hold(hold_id, -amount)
        HOLDS.append(("release", amount))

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
        if "charge" in FAULTS:
            raise RuntimeError("ledger down")
        if idempotency_key is not None:
            if idempotency_key in KEYS or idempotency_key in KEYS_PENDING.get(id(self.session), set()):
                return
            KEYS_PENDING.setdefault(id(self.session), set()).add(idempotency_key)
        BILLED.append(("charge", billed))
        TOOLS.append(dict(tools))
        entry = ("charge", str(organization_id), amount, description, api_key_id)
        PENDING.setdefault(id(self.session), []).append(entry)


def register(container: Container) -> None:
    container.bind(ModelProviderPort, Fleet)
    container.bind(BillingPort, ProbeBilling)
"""
MASTER = {API_KEY_HEADER: "Bearer test-master-key"}
# $1,000 per million tokens either way, so the 15 tokens below cost $0.015.
USAGE = CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
COST = Decimal("0.015")

_NAMES = (f"{MODULE}_{n}" for n in itertools.count())


@pytest.fixture(autouse=True)
def _no_ambient_provider_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """A developer's own shell key would credential the ladder and skip the fleet."""
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)


@contextmanager
def _session_ledger(probe: ModuleType) -> Iterator[None]:
    """Land a probe session's pending entries and holds when it commits, and drop them when it rolls back or closes."""
    commit, rollback, close = AsyncSession.commit, AsyncSession.rollback, AsyncSession.close

    async def committed(self: AsyncSession) -> None:
        await commit(self)
        if any(self is session for session in probe.SESSIONS):
            probe.LEDGER.extend(probe.PENDING.pop(id(self), []))
            for hold_id, change in probe.HELD_PENDING.pop(id(self), []):
                probe.HELD["amount"] += change
                (probe.OPEN.add if change > 0 else probe.OPEN.discard)(hold_id)
            probe.KEYS.update(probe.KEYS_PENDING.pop(id(self), set()))

    def dropped(self: AsyncSession) -> None:
        probe.PENDING.pop(id(self), None)
        probe.HELD_PENDING.pop(id(self), None)
        probe.KEYS_PENDING.pop(id(self), None)

    async def rolled_back(self: AsyncSession) -> None:
        await rollback(self)
        dropped(self)

    async def closed(self: AsyncSession) -> None:
        await close(self)
        dropped(self)

    with (
        patch.object(AsyncSession, "commit", committed),
        patch.object(AsyncSession, "rollback", rolled_back),
        patch.object(AsyncSession, "close", closed),
    ):
        yield


@pytest.fixture
def billed(
    postgres_url: str, clean_database: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[tuple[TestClient, ModuleType]]:
    yield from _billed(postgres_url, tmp_path, monkeypatch)


@pytest.fixture
def billed_decisions(
    postgres_url: str, clean_database: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[tuple[TestClient, ModuleType]]:
    """``billed``, with a decisions provider on the deployment's own key."""
    yield from _billed(postgres_url, tmp_path, monkeypatch, decision_providers={"typesafe": {"api_key": "ts-ours"}})


@pytest.fixture
def billed_search(
    postgres_url: str, clean_database: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[tuple[TestClient, ModuleType]]:
    """``billed``, with a search tool on the deployment's account that reports what each search cost it."""
    options = {"hits": [{"url": "https://otari.example"}], "cost": 0.007}
    tools = {"fake-search": {"provider": "fake", "options": options}}
    yield from _billed(postgres_url, tmp_path, monkeypatch, search_tools=tools)


@pytest.fixture
def billed_in_loop_search(
    postgres_url: str, clean_database: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[tuple[TestClient, ModuleType]]:
    """``billed``, with the in-loop search on a search tool on the deployment's account that its own row prices."""
    tools = {FAKE_SEARCH: {"provider": "fake", "options": {"hits": [{"url": "https://otari.example"}]}}}
    yield from _billed(postgres_url, tmp_path, monkeypatch, search_tools=tools, web_search_extract=False)


@pytest.fixture
def billed_legacy_search(
    postgres_url: str, clean_database: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[tuple[TestClient, ModuleType]]:
    """``billed``, searching only through the legacy settings' Tavily key, which the deployment pays for."""
    monkeypatch.delenv("OTARI_WEB_SEARCH_URL", raising=False)
    yield from _billed(
        postgres_url, tmp_path, monkeypatch, web_search_provider="tavily", web_search_provider_api_key="tvly-ours"
    )


@pytest.fixture
def billed_strict(
    postgres_url: str, clean_database: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[tuple[TestClient, ModuleType]]:
    """``billed``, with ``require_pricing`` on as it is by default."""
    yield from _billed(postgres_url, tmp_path, monkeypatch, require_pricing=True)


@pytest.fixture
def billed_sandbox(
    postgres_url: str, clean_database: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[tuple[TestClient, ModuleType]]:
    """``billed``, with a sandbox on the deployment's account that no test reaches."""
    yield from _billed(postgres_url, tmp_path, monkeypatch, sandbox_url="http://sandbox.invalid")


def _billed(
    postgres_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **settings: Any
) -> Generator[tuple[TestClient, ModuleType]]:
    name = next(_NAMES)
    (tmp_path / f"{name}.py").write_text(PROBE_BOOTSTRAP)
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop(name, None)
    config = GatewayConfig(
        database_url=postgres_url,
        master_key="test-master-key",
        auto_migrate=False,
        require_pricing=settings.pop("require_pricing", False),
        model_discovery=False,
        # The gateway's own key for one provider, which the fleet must never displace.
        providers={"anthropic": {"api_key": "sk-ant"}},
        routing=RoutingConfig.model_validate(
            {
                "policies": {
                    # A fleet candidate first, then the gateway's own key.
                    "fleet_first": {
                        "select": [{"default": "openai:gpt-4o"}],
                        "on_failure": ["anthropic:claude-opus-4"],
                    },
                    # The gateway's own key first, then a fleet candidate.
                    "fleet_second": {
                        "select": [{"default": "anthropic:claude-opus-4"}],
                        "on_failure": ["openai:gpt-4o"],
                    },
                    # Fleet candidates only.
                    "fleet_only": {
                        "select": [{"default": "openai:gpt-4o"}],
                        "on_failure": ["openai:gpt-4o-mini"],
                    },
                }
            }
        ),
        bootstrap=f"{name}:register",
        **settings,
    )
    try:
        for client in build_test_client(config):
            probe = sys.modules[name]
            with _session_ledger(probe):
                yield client, probe
    finally:
        sys.modules.pop(name, None)


@pytest.fixture
def gateway_logs(caplog: pytest.LogCaptureFixture) -> Iterator[pytest.LogCaptureFixture]:
    """The gateway logger does not propagate, so caplog sees it only with its handler attached."""
    gateway_logger.addHandler(caplog.handler)
    caplog.set_level(logging.WARNING, logger="gateway")
    try:
        yield caplog
    finally:
        gateway_logger.removeHandler(caplog.handler)


def _price(client: TestClient, model_key: str) -> None:
    response = client.post(
        f"{API_ROOT}/pricing",
        json={"model_key": model_key, "input_price_per_million": 1000.0, "output_price_per_million": 1000.0},
        headers=MASTER,
    )
    assert response.status_code == status.HTTP_200_OK, response.text


def _key(client: TestClient, *, exempt: bool = False) -> dict[str, Any]:
    budget = client.post(f"{API_ROOT}/budgets", json={"max_budget": 100.0}, headers=MASTER)
    assert budget.status_code == status.HTTP_200_OK, budget.text
    user = client.post(
        f"{API_ROOT}/users", json={"user_id": "billed", "budget_id": budget.json()["budget_id"]}, headers=MASTER
    )
    assert user.status_code == status.HTTP_200_OK, user.text
    body = {"scopes": ALL_KEY_SCOPES, "key_name": "billed", "user_id": "billed", "exclude_from_budget": exempt}
    created = client.post(f"{API_ROOT}/keys", json=body, headers=MASTER)
    assert created.status_code == status.HTTP_200_OK, created.text
    key: dict[str, Any] = created.json()
    return key


def _auth(key: dict[str, Any]) -> dict[str, str]:
    return {API_KEY_HEADER: f"Bearer {key['key']}"}


def _user(client: TestClient) -> dict[str, Any]:
    user: dict[str, Any] = client.get(f"{API_ROOT}/users/billed", headers=MASTER).json()
    return user


def _deployment_paid_flags(make_session: Callable[[], Session]) -> list[bool]:
    with make_session() as db:
        return list(db.scalars(select(UsageLog.deployment_paid).where(UsageLog.user_id == "billed")))


def _completion(model: str) -> ChatCompletion:
    return ChatCompletion(
        id="chatcmpl-billed",
        object="chat.completion",
        created=0,
        model=model,
        choices=[Choice(index=0, message=ChatCompletionMessage(role="assistant", content="hi"), finish_reason="stop")],
        usage=USAGE,
    )


def _provider(model: str, *, stream: bool) -> AsyncMock:
    async def acompletion(**kwargs: Any) -> Any:
        if not stream:
            return _completion(model)

        async def chunks() -> AsyncIterator[ChatCompletionChunk]:
            yield ChatCompletionChunk(
                id="chunk-1",
                object="chat.completion.chunk",
                created=0,
                model=model,
                choices=[ChunkChoice(index=0, delta=ChoiceDelta(role="assistant", content="hi"), finish_reason="stop")],
            )
            yield ChatCompletionChunk(
                id="chunk-1", object="chat.completion.chunk", created=0, model=model, choices=[], usage=USAGE
            )

        return chunks()

    return AsyncMock(side_effect=acompletion)


def _chat(client: TestClient, key: dict[str, Any], model: str, *, stream: bool = False) -> tuple[Any, AsyncMock]:
    provider = _provider(model, stream=stream)
    with patch("gateway.api.routes.chat.acompletion", new=provider):
        response = client.post(
            f"{API_ROOT}/chat/completions",
            json={"model": model, "messages": [{"role": "user", "content": "Hi"}], "stream": stream},
            headers=_auth(key),
        )
        # A streamed body settles while it is read, inside the patch.
        response.read()
    return response, provider


def test_a_deployment_paid_completion_is_gated_then_charged_its_settled_cost(
    billed: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)

    response, provider = _chat(client, key, "openai:gpt-4o")

    assert response.status_code == status.HTTP_200_OK, response.text
    assert provider.call_args.kwargs["api_key"] == "fleet-key"
    (organization,) = {org for _, org in probe.GATES}
    assert [gate for gate, _ in probe.GATES] == ["apply_due_credit", "require_funds_on_deposit"]
    # Landed with the settlement's commit, once, on the organization that was gated.
    assert probe.LEDGER == [("charge", organization, COST, "openai:gpt-4o", key["id"])]
    served = BilledModel(provider="openai", model="gpt-4o", open_weights=False)
    assert probe.BILLED == [("gate", served), ("charge", served)]
    user = _user(client)
    assert user["spend"] == pytest.approx(float(COST))
    assert user["reserved"] == pytest.approx(0.0)
    assert _deployment_paid_flags(db_session_factory) == [True]


def test_a_completion_over_its_organizations_concurrency_limit_waits_then_is_refused(
    billed: tuple[TestClient, ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)
    probe.LIMIT["concurrency"] = 1
    monkeypatch.setattr(pipeline, "_ORGANIZATION_SLOT_WAIT_SEC", 0.05)

    served, _ = _chat(client, key, "openai:gpt-4o")
    assert served.status_code == status.HTTP_200_OK, served.text
    (organization,) = {org for _, org in probe.GATES}
    store: RateLimitStorePort = cast(FastAPI, client.app).state.rate_limit_store
    slot = f"organization:{organization}:concurrent"
    # The served request gave its slot back when its response ended, so another request can take it.
    other = asyncio.run(store.acquire(slot, 1, 60.0))
    assert other is not None

    refused, provider = _chat(client, key, "openai:gpt-4o")

    assert refused.status_code == status.HTTP_429_TOO_MANY_REQUESTS, refused.text
    assert refused.headers[ERROR_CODE_HEADER] == RATE_LIMITED
    assert refused.headers["Retry-After"] == "1"
    assert refused.headers[RATE_LIMIT_RULE_HEADER] == "organization_concurrency"
    provider.assert_not_awaited()
    assert len(probe.LEDGER) == 1
    assert _user(client)["reserved"] == pytest.approx(0.0)
    asyncio.run(store.release(slot, other))


def test_a_completion_canceled_while_waiting_for_a_slot_gives_its_reservation_back(
    billed: tuple[TestClient, ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)

    async def canceled(ctx: Any, charge: Any) -> None:
        raise asyncio.CancelledError

    monkeypatch.setattr(pipeline, "_hold_organization_slot", canceled)

    with pytest.raises((asyncio.CancelledError, concurrent.futures.CancelledError)):
        _chat(client, key, "openai:gpt-4o")

    assert _user(client)["reserved"] == pytest.approx(0.0)


def test_a_failover_canceled_while_waiting_for_a_slot_gives_its_reservation_back(
    billed: tuple[TestClient, ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _probe = billed
    _price(client, "openai:gpt-4o")
    _price(client, "anthropic:claude-opus-4")
    key = _key(client)

    waits: list[Any] = []
    held: list[Decimal] = []
    hold = pipeline._hold_organization_slot

    async def canceled(ctx: Any, charge: Any) -> None:
        # The head (the gateway's own key) is admitted with nothing to charge; only the fleet fallback waits.
        if charge is None:
            await hold(ctx, charge)
            return
        waits.append(charge)
        held.append(ctx.reservation.estimate if ctx.reservation is not None else Decimal(0))
        raise asyncio.CancelledError

    monkeypatch.setattr(pipeline, "_hold_organization_slot", canceled)

    tried: list[str] = []

    async def acompletion(**kwargs: Any) -> Any:
        tried.append(kwargs["model"])
        request = httpx.Request("POST", "http://upstream")
        raise httpx.HTTPStatusError("down", request=request, response=httpx.Response(503, request=request))

    with (
        patch("gateway.api.routes.chat.acompletion", new=AsyncMock(side_effect=acompletion)),
        # The test client hands the server's cancellation back as concurrent.futures' own.
        pytest.raises((asyncio.CancelledError, concurrent.futures.CancelledError)),
    ):
        client.post(
            f"{API_ROOT}/chat/completions",
            json={"model": "fleet_second", "messages": [{"role": "user", "content": "Hi"}]},
            headers=_auth(key),
        )
    # The head was tried and failed over: the fallback's wait is what was canceled.

    assert len(waits) == 1
    assert tried == ["anthropic:claude-opus-4"]
    assert held[0] > 0
    assert _user(client)["reserved"] == pytest.approx(0.0)


def test_a_deployment_paid_stream_is_charged_once_after_it_ends(
    billed: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)

    response, _ = _chat(client, key, "openai:gpt-4o", stream=True)

    assert response.status_code == status.HTTP_200_OK, response.text
    assert "[DONE]" in response.text
    assert [(entry[0], entry[2], entry[3]) for entry in probe.LEDGER] == [("charge", COST, "openai:gpt-4o")]
    assert _user(client)["reserved"] == pytest.approx(0.0)
    assert _deployment_paid_flags(db_session_factory) == [True]


_REFUSAL_FORMATS = pytest.mark.parametrize(
    ("path", "body", "error_body"),
    [
        (
            "/chat/completions",
            {"messages": [{"role": "user", "content": "Hi"}]},
            lambda detail: {"detail": detail, "code": INSUFFICIENT_FUNDS},
        ),
        (
            "/messages",
            {"max_tokens": 16, "messages": [{"role": "user", "content": "Hi"}]},
            lambda detail: {
                "type": "error",
                "error": {"type": "invalid_request_error", "message": detail},
                "code": INSUFFICIENT_FUNDS,
            },
        ),
        ("/responses", {"input": "Hi"}, lambda detail: {"detail": detail, "code": INSUFFICIENT_FUNDS}),
    ],
    ids=["chat", "messages", "responses"],
)


@_REFUSAL_FORMATS
def test_an_organization_without_funds_is_refused_before_dispatch(
    billed: tuple[TestClient, ModuleType],
    db_session_factory: Callable[[], Session],
    path: str,
    body: dict[str, Any],
    error_body: Any,
) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)
    probe.FUNDS["available"] = Decimal("0")

    with (
        patch("gateway.api.routes.chat.acompletion", new=AsyncMock()) as chat_call,
        patch("gateway.api.routes.responses.aresponses", new=AsyncMock()) as responses_call,
    ):
        response = client.post(f"{API_ROOT}{path}", json={"model": "openai:gpt-4o", **body}, headers=_auth(key))

    assert response.status_code == status.HTTP_402_PAYMENT_REQUIRED, response.text
    assert response.headers[ERROR_CODE_HEADER] == INSUFFICIENT_FUNDS
    detail = "Insufficient funds ($0.00) to serve this request."
    payload = response.json()
    expected = error_body(detail)
    assert {name: payload.get(name) for name in expected} == expected
    assert "billing_url" not in payload
    assert BILLING_URL_HEADER not in response.headers
    chat_call.assert_not_called()
    responses_call.assert_not_called()
    assert probe.LEDGER == []
    # The preamble's hold is given back, and the refusal is on the activity log.
    assert _user(client)["reserved"] == pytest.approx(0.0)
    rows = client.get(f"{API_ROOT}/usage", params={"user_id": "billed"}, headers=MASTER).json()
    assert [(row["status"], row["status_code"], row["provider"]) for row in rows] == [("error", 402, "openai")]
    # Refused before it was served, so nothing the deployment paid for.
    assert _deployment_paid_flags(db_session_factory) == [False]


@_REFUSAL_FORMATS
def test_a_refusal_for_insufficient_funds_names_where_to_add_them(
    billed: tuple[TestClient, ModuleType], path: str, body: dict[str, Any], error_body: Any
) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)
    url = "https://otari.example/billing"
    probe.FUNDS.update(available=Decimal("0"), action_url=url)

    response = client.post(f"{API_ROOT}{path}", json={"model": "openai:gpt-4o", **body}, headers=_auth(key))

    assert response.status_code == status.HTTP_402_PAYMENT_REQUIRED, response.text
    assert response.headers[BILLING_URL_HEADER] == url
    payload = response.json()
    detail = f"Insufficient funds ($0.00) to serve this request. Add funds at {url}."
    expected = {**error_body(detail), "billing_url": url}
    assert {name: payload.get(name) for name in expected} == expected


_OPENAI_ROUTES = pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/chat/completions", {"messages": [{"role": "user", "content": "Hi"}]}),
        ("/chat/completions", {"messages": [{"role": "user", "content": "Hi"}], "stream": True}),
        ("/responses", {"input": "Hi"}),
    ],
    ids=["chat", "chat-stream", "responses"],
)


@_OPENAI_ROUTES
@pytest.mark.parametrize("url", [None, "https://otari.example/billing"], ids=["no-url", "url"])
def test_an_openai_client_is_given_the_reason_for_a_refusal_for_insufficient_funds(
    billed: tuple[TestClient, ModuleType], path: str, body: dict[str, Any], url: str | None
) -> None:
    """OpenAI's SDKs read only ``error.message``, and hand ``error`` to callers as the exception's body."""
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)
    probe.FUNDS.update(available=Decimal("0"), action_url=url)

    response = client.post(f"{API_ROOT}{path}", json={"model": "openai:gpt-4o", **body}, headers=_auth(key))

    assert response.status_code == status.HTTP_402_PAYMENT_REQUIRED, response.text
    assert response.headers["content-type"].startswith("application/json")
    detail = "Insufficient funds ($0.00) to serve this request."
    if url is not None:
        detail = f"{detail[:-1]}. Add funds at {url}."
        assert response.headers[BILLING_URL_HEADER] == url
    else:
        assert BILLING_URL_HEADER not in response.headers
    link = {} if url is None else {"billing_url": url}
    assert response.json() == {
        "detail": detail,
        "code": INSUFFICIENT_FUNDS,
        **link,
        "error": {
            "message": detail,
            "type": "invalid_request_error",
            "detail": detail,
            "code": INSUFFICIENT_FUNDS,
            **link,
        },
    }
    assert response.headers[ERROR_CODE_HEADER] == INSUFFICIENT_FUNDS
    assert response.headers[REQUEST_ID_HEADER]


@pytest.mark.parametrize("url", [None, "https://otari.example/billing"], ids=["no-url", "url"])
def test_an_embeddings_refusal_for_insufficient_funds_is_readable_to_an_openai_client(
    billed: tuple[TestClient, ModuleType], url: str | None
) -> None:
    client, probe = billed
    _price(client, "openai:text-embedding-3-small")
    key = _key(client)
    probe.FUNDS.update(available=Decimal("0"), action_url=url)

    response = client.post(
        f"{API_ROOT}/embeddings",
        json={"model": "openai:text-embedding-3-small", "input": "Hi"},
        headers=_auth(key),
    )

    assert response.status_code == status.HTTP_402_PAYMENT_REQUIRED, response.text
    payload = response.json()
    assert payload["error"]["message"] == payload["detail"]
    assert payload["error"]["code"] == INSUFFICIENT_FUNDS
    assert payload["error"].get("billing_url") == url
    assert payload.get("billing_url") == url


@_OPENAI_ROUTES
def test_an_openai_client_is_told_a_model_needs_a_price_not_funds(
    billed_strict: tuple[TestClient, ModuleType], path: str, body: dict[str, Any]
) -> None:
    client, probe = billed_strict
    key = _key(client)
    probe.FUNDS["available"] = Decimal("0")

    response = client.post(f"{API_ROOT}{path}", json={"model": "openai:gpt-4o-unpriced", **body}, headers=_auth(key))

    assert response.status_code == status.HTTP_402_PAYMENT_REQUIRED, response.text
    payload = response.json()
    assert response.headers[ERROR_CODE_HEADER] == PRICING_REQUIRED
    assert payload["code"] == PRICING_REQUIRED
    assert payload["error"]["code"] == PRICING_REQUIRED
    assert payload["error"]["type"] == "invalid_request_error"
    assert payload["error"]["message"] == payload["detail"]
    assert "billing_url" not in payload["error"]


def test_an_openai_route_error_that_is_not_a_402_is_wrapped_too(billed: tuple[TestClient, ModuleType]) -> None:
    client, _ = billed

    response = client.post(
        f"{API_ROOT}/chat/completions",
        json={"model": "openai:gpt-4o", "messages": [{"role": "user", "content": "Hi"}]},
        headers={API_KEY_HEADER: "Bearer not-a-key"},
    )

    assert response.status_code == status.HTTP_401_UNAUTHORIZED, response.text
    payload = response.json()
    assert payload["error"]["message"] == payload["detail"]
    assert payload["error"]["type"] == "authentication_error"


def test_the_messages_refusal_keeps_its_anthropic_envelope_alone(billed: tuple[TestClient, ModuleType]) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)
    url = "https://otari.example/billing"
    probe.FUNDS.update(available=Decimal("0"), action_url=url)

    response = client.post(
        f"{API_ROOT}/messages",
        json={"model": "openai:gpt-4o", "max_tokens": 16, "messages": [{"role": "user", "content": "Hi"}]},
        headers=_auth(key),
    )

    assert response.status_code == status.HTTP_402_PAYMENT_REQUIRED, response.text
    detail = f"Insufficient funds ($0.00) to serve this request. Add funds at {url}."
    assert response.json() == {
        "type": "error",
        "error": {"type": "invalid_request_error", "message": detail},
        "code": INSUFFICIENT_FUNDS,
        "billing_url": url,
    }


def test_a_request_on_the_gateways_own_key_never_reaches_billing(
    billed: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    client, probe = billed
    _price(client, "anthropic:claude-opus-4")
    key = _key(client)

    response, provider = _chat(client, key, "anthropic:claude-opus-4")

    assert response.status_code == status.HTTP_200_OK, response.text
    assert provider.call_args.kwargs["api_key"] == "sk-ant"
    assert probe.GATES == []
    assert probe.LEDGER == []
    assert _user(client)["spend"] == pytest.approx(float(COST))
    assert _deployment_paid_flags(db_session_factory) == [False]


def test_an_unpriced_deployment_paid_completion_is_not_charged_and_says_so(
    billed: tuple[TestClient, ModuleType], gateway_logs: pytest.LogCaptureFixture
) -> None:
    client, probe = billed
    key = _key(client)

    response, _ = _chat(client, key, "openai:gpt-4o-unpriced")

    assert response.status_code == status.HTTP_200_OK, response.text
    assert len(probe.GATES) == 2
    assert probe.LEDGER == []
    warnings = [r.getMessage() for r in gateway_logs.records if r.levelno == logging.WARNING]
    assert any("gpt-4o-unpriced" in message and "not charged" in message for message in warnings), warnings


def test_a_failed_charge_still_serves_and_settles_the_budget(
    billed: tuple[TestClient, ModuleType], gateway_logs: pytest.LogCaptureFixture
) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)
    probe.FAULTS.add("charge")

    response, _ = _chat(client, key, "openai:gpt-4o")

    assert response.status_code == status.HTTP_200_OK, response.text
    assert probe.LEDGER == []
    user = _user(client)
    assert user["spend"] == pytest.approx(float(COST))
    assert user["reserved"] == pytest.approx(0.0)
    errors = [r.getMessage() for r in gateway_logs.records if r.levelno == logging.ERROR]
    assert any("deployment-paid" in message and "request_id=" in message for message in errors), errors


def _routed(client: TestClient, key: dict[str, Any], policy: str, *, failing: str) -> tuple[Any, AsyncMock]:
    async def acompletion(**kwargs: Any) -> Any:
        if kwargs["model"] == failing:
            request = httpx.Request("POST", "http://upstream")
            raise httpx.HTTPStatusError("down", request=request, response=httpx.Response(503, request=request))
        return _completion(kwargs["model"].split(":", 1)[1])

    provider = AsyncMock(side_effect=acompletion)
    with patch("gateway.api.routes.chat.acompletion", new=provider):
        response = client.post(
            f"{API_ROOT}/chat/completions",
            json={"model": policy, "messages": [{"role": "user", "content": "Hi"}]},
            headers=_auth(key),
        )
    return response, provider


def test_a_policy_falls_over_onto_a_deployment_paid_candidate_and_charges_it(
    billed: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    _price(client, "anthropic:claude-opus-4")
    key = _key(client)

    response, provider = _routed(client, key, "fleet_second", failing="anthropic:claude-opus-4")

    assert response.status_code == status.HTTP_200_OK, response.text
    assert [call.kwargs["api_key"] for call in provider.call_args_list] == ["sk-ant", "fleet-key"]
    assert [(entry[0], entry[2], entry[3]) for entry in probe.LEDGER] == [("charge", COST, "openai:gpt-4o")]
    assert _user(client)["reserved"] == pytest.approx(0.0)
    with db_session_factory() as db:
        served = db.scalars(select(UsageLog.deployment_paid).where(UsageLog.status == "success")).all()
    assert served == [True]


def test_a_policy_skips_a_deployment_paid_candidate_its_organization_cannot_fund(
    billed: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    _price(client, "anthropic:claude-opus-4")
    key = _key(client)
    probe.FUNDS["available"] = Decimal("0")

    response, provider = _routed(client, key, "fleet_first", failing="none")

    assert response.status_code == status.HTTP_200_OK, response.text
    assert [call.kwargs["api_key"] for call in provider.call_args_list] == ["sk-ant"]
    assert probe.LEDGER == []
    with db_session_factory() as db:
        served = db.scalars(select(UsageLog.deployment_paid).where(UsageLog.status == "success")).all()
    assert served == [False]


def test_a_policy_its_organization_cannot_fund_anywhere_is_refused_once_against_its_first_model(
    billed: tuple[TestClient, ModuleType],
) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    _price(client, "openai:gpt-4o-mini")
    key = _key(client)
    probe.FUNDS.update(available=Decimal("0"), action_url="https://otari.example/billing")

    response, provider = _routed(client, key, "fleet_only", failing="none")

    assert response.status_code == status.HTTP_402_PAYMENT_REQUIRED, response.text
    assert response.headers[ERROR_CODE_HEADER] == INSUFFICIENT_FUNDS
    assert response.json()["billing_url"] == "https://otari.example/billing"
    provider.assert_not_called()
    rows = client.get(f"{API_ROOT}/usage", params={"user_id": "billed"}, headers=MASTER).json()
    assert [(row["status_code"], row["model"]) for row in rows] == [(402, "gpt-4o")]
    assert _user(client)["reserved"] == pytest.approx(0.0)


def test_a_policy_skips_a_deployment_paid_candidate_with_no_free_slot(
    billed: tuple[TestClient, ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    _price(client, "anthropic:claude-opus-4")
    key = _key(client)
    # One served request names the organization whose slot is then taken.
    assert _chat(client, key, "openai:gpt-4o")[0].status_code == status.HTTP_200_OK
    (organization,) = {org for _, org in probe.GATES}
    probe.LIMIT["concurrency"] = 1
    monkeypatch.setattr(pipeline, "_ORGANIZATION_SLOT_WAIT_SEC", 0.05)
    store: RateLimitStorePort = cast(FastAPI, client.app).state.rate_limit_store
    slot = f"organization:{organization}:concurrent"
    taken = asyncio.run(store.acquire(slot, 1, 60.0))
    assert taken is not None

    response, provider = _routed(client, key, "fleet_first", failing="none")

    assert response.status_code == status.HTTP_200_OK, response.text
    assert [call.kwargs["api_key"] for call in provider.call_args_list] == ["sk-ant"]
    assert len(probe.LEDGER) == 1
    asyncio.run(store.release(slot, taken))


def test_embeddings_on_a_deployment_paid_credential_are_gated_then_charged(
    billed: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    client, probe = billed
    _price(client, "openai:text-embedding-3-small")
    key = _key(client)
    embedded = CreateEmbeddingResponse(
        data=[Embedding(embedding=[0.1], index=0, object="embedding")],
        model="text-embedding-3-small",
        object="list",
        usage=Usage(prompt_tokens=15, total_tokens=15),
    )

    with patch("gateway.api.routes.embeddings.aembedding", new=AsyncMock(return_value=embedded)) as call:
        response = client.post(
            f"{API_ROOT}/embeddings", json={"model": "openai:text-embedding-3-small", "input": "hi"}, headers=_auth(key)
        )

    assert response.status_code == status.HTTP_200_OK, response.text
    assert call.await_args is not None
    assert call.await_args.kwargs["api_key"] == "fleet-key"
    assert [gate for gate, _ in probe.GATES] == ["apply_due_credit", "require_funds_on_deposit"]
    assert [(entry[0], entry[3]) for entry in probe.LEDGER] == [("charge", "openai:text-embedding-3-small")]
    assert _deployment_paid_flags(db_session_factory) == [True]
    # The estimate was held for the call and given back before its charge.
    assert [entry[0] for entry in probe.HOLDS] == ["hold", "release"]
    assert probe.HELD["amount"] == 0

    probe.FUNDS["available"] = Decimal("0")
    with patch("gateway.api.routes.embeddings.aembedding", new=AsyncMock(return_value=embedded)) as refused_call:
        refused = client.post(
            f"{API_ROOT}/embeddings", json={"model": "openai:text-embedding-3-small", "input": "hi"}, headers=_auth(key)
        )

    assert refused.status_code == status.HTTP_402_PAYMENT_REQUIRED, refused.text
    assert refused.headers[ERROR_CODE_HEADER] == INSUFFICIENT_FUNDS
    refused_call.assert_not_called()
    assert _user(client)["reserved"] == pytest.approx(0.0)


async def _commit_fails(session: AsyncSession) -> bool:
    """``release_session`` when its commit fails: the session is rolled back and nothing it wrote lands."""
    await session.rollback()
    return False


async def _commit_lands_then_fails(session: AsyncSession) -> bool:
    """``release_session`` when its commit lands but reports a failure, as a lost acknowledgement does."""
    await session.commit()
    return False


def test_an_embedding_whose_hold_commit_landed_unacknowledged_is_released(
    billed: tuple[TestClient, ModuleType],
) -> None:
    client, probe = billed
    _price(client, "openai:text-embedding-3-small")
    key = _key(client)

    with (
        patch("gateway.api.routes._passthrough.release_session", new=_commit_lands_then_fails),
        patch("gateway.api.routes.embeddings.aembedding", new=AsyncMock()) as call,
    ):
        response = client.post(
            f"{API_ROOT}/embeddings", json={"model": "openai:text-embedding-3-small", "input": "hi"}, headers=_auth(key)
        )

    assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE, response.text
    call.assert_not_called()
    assert [entry[0] for entry in probe.HOLDS] == ["hold", "release"]
    assert probe.HOLDS[-1] == ("release", probe.HOLDS[0][1])
    assert probe.HELD["amount"] == 0


def test_an_embedding_whose_hold_does_not_commit_is_not_served(billed: tuple[TestClient, ModuleType]) -> None:
    client, probe = billed
    _price(client, "openai:text-embedding-3-small")
    key = _key(client)

    with (
        patch("gateway.api.routes._passthrough.release_session", new=_commit_fails),
        patch("gateway.api.routes.embeddings.aembedding", new=AsyncMock()) as call,
    ):
        response = client.post(
            f"{API_ROOT}/embeddings", json={"model": "openai:text-embedding-3-small", "input": "hi"}, headers=_auth(key)
        )

    assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE, response.text
    call.assert_not_called()
    # The hold is ended by its name in case the commit landed; this one did not, so the release lands nothing.
    assert probe.HOLDS[1:] == [("release", probe.HOLDS[0][1], "nothing held")]
    assert probe.HELD["amount"] == 0
    assert probe.LEDGER == []
    assert _user(client)["reserved"] == pytest.approx(0.0)


class _ServesVideo:
    SUPPORTS_VIDEO_GENERATION = True


VIDEO_MODEL = "openai:sora-2"
# $0.10 a second, so the eight seconds every start below asks for are held as $0.80.
VIDEO_ESTIMATE = Decimal("0.8")


def _price_video(client: TestClient) -> None:
    rates = {"video": {"output": {"price": 0.1, "unit": "second"}}}
    response = client.post(f"{API_ROOT}/pricing", json={"model_key": VIDEO_MODEL, "rates": rates}, headers=MASTER)
    assert response.status_code == status.HTTP_200_OK, response.text


def _video(
    video_id: str, video_status: Literal["queued", "in_progress", "completed", "failed"] = "queued", **fields: Any
) -> VideoJob:
    return VideoJob(id=video_id, model="sora-2", status=video_status, created_at=1_700_000_000, **fields)


def _start_video(
    client: TestClient,
    key: dict[str, Any],
    video_id: str,
    video_status: Literal["queued", "in_progress", "completed", "failed"] = "queued",
) -> tuple[Any, AsyncMock]:
    provider = AsyncMock(return_value=_video(video_id, video_status))
    with (
        patch("gateway.api.routes.videos.avideo_generation", new=provider),
        patch("gateway.api.routes.videos.AnyLLM.get_provider_class", return_value=_ServesVideo),
    ):
        response = client.post(
            f"{API_ROOT}/videos", json={"model": VIDEO_MODEL, "prompt": "a cat", "seconds": 8}, headers=_auth(key)
        )
    return response, provider


def _read_video(client: TestClient, key: dict[str, Any], job: VideoJob) -> Any:
    with patch("gateway.api.routes.videos.aretrieve_video", new=AsyncMock(return_value=job)):
        return client.get(f"{API_ROOT}/videos/{job.id}", headers=_auth(key))


def _charges(probe: ModuleType) -> list[Decimal]:
    return [entry[2] for entry in probe.LEDGER if entry[0] == "charge"]


def test_a_deployment_paid_video_holds_its_estimate_until_it_is_charged(
    billed: tuple[TestClient, ModuleType],
) -> None:
    client, probe = billed
    _price_video(client)
    key = _key(client)

    started, _ = _start_video(client, key, "video_held")

    assert started.status_code == status.HTTP_200_OK, started.text
    assert [entry[:2] for entry in probe.HOLDS] == [("hold", VIDEO_ESTIMATE)]
    assert probe.HELD["amount"] == VIDEO_ESTIMATE
    assert _charges(probe) == []

    read = _read_video(client, key, _video("video_held", "completed", seconds=8))

    assert read.status_code == status.HTTP_200_OK, read.text
    assert probe.HOLDS[-1] == ("release", VIDEO_ESTIMATE)
    assert probe.HELD["amount"] == 0
    assert _charges(probe) == [VIDEO_ESTIMATE]

    # A second read neither charges nor releases again.
    _read_video(client, key, _video("video_held", "completed", seconds=8))
    assert _charges(probe) == [VIDEO_ESTIMATE]
    assert len(probe.HOLDS) == 2


def test_videos_started_together_cannot_all_pass_on_the_same_funds(
    billed: tuple[TestClient, ModuleType],
) -> None:
    """The deposit gate alone lets every concurrent start pass on $1; the hold lets one through."""
    client, probe = billed
    _price_video(client)
    key = _key(client)
    probe.FUNDS["available"] = Decimal("1")

    first, _ = _start_video(client, key, "video_first")
    second, provider = _start_video(client, key, "video_second")

    assert first.status_code == status.HTTP_200_OK, first.text
    assert second.status_code == status.HTTP_402_PAYMENT_REQUIRED, second.text
    assert second.headers[ERROR_CODE_HEADER] == INSUFFICIENT_FUNDS
    provider.assert_not_called()
    assert _user(client)["reserved"] == pytest.approx(0.0)


def test_a_failed_video_gives_its_hold_back_uncharged(billed: tuple[TestClient, ModuleType]) -> None:
    client, probe = billed
    _price_video(client)
    key = _key(client)
    _start_video(client, key, "video_failed")

    read = _read_video(client, key, _video("video_failed", "failed"))

    assert read.status_code == status.HTTP_200_OK, read.text
    assert probe.HOLDS[-1] == ("release", VIDEO_ESTIMATE)
    assert probe.HELD["amount"] == 0
    assert _charges(probe) == []


def test_a_video_whose_start_reports_it_failed_gives_its_hold_back_at_once(
    billed: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    client, probe = billed
    _price_video(client)
    key = _key(client)

    started, _ = _start_video(client, key, "video_dead_on_arrival", "failed")

    assert started.status_code == status.HTTP_200_OK, started.text
    assert probe.HOLDS[-1] == ("release", VIDEO_ESTIMATE)
    assert probe.HELD["amount"] == 0
    assert _charges(probe) == []
    with db_session_factory() as db:
        ended = db.scalar(select(VideoJobRecord.ended_at).where(VideoJobRecord.id == "video_dead_on_arrival"))
    assert ended is not None


def test_a_video_nobody_reads_back_is_charged_by_the_settlement_sweep(
    billed: tuple[TestClient, ModuleType],
) -> None:
    client, probe = billed
    _price_video(client)
    key = _key(client)
    _start_video(client, key, "video_unread")
    app = cast(FastAPI, client.app)
    later = datetime.now(UTC) + SETTLE_AFTER + timedelta(seconds=1)
    sweep = partial(sweep_unsettled_videos, app.state.config, app.state.container, now=later)
    portal = client.portal
    assert portal is not None

    with patch(
        "gateway.api.routes._video_settlement.aretrieve_video", new=AsyncMock(return_value=_video("video_unread"))
    ):
        still_running = portal.call(sweep)
    with patch(
        "gateway.api.routes._video_settlement.aretrieve_video",
        new=AsyncMock(return_value=_video("video_unread", "completed", seconds=8)),
    ):
        settled = portal.call(sweep)
        settled_again = portal.call(sweep)

    assert (still_running, settled, settled_again) == (0, 1, 0)
    assert _charges(probe) == [VIDEO_ESTIMATE]
    assert probe.HELD["amount"] == 0


def _sweep_videos(client: TestClient, *, after: timedelta = SETTLE_AFTER, limit: int = 50) -> int:
    app = cast(FastAPI, client.app)
    later = datetime.now(UTC) + after + timedelta(seconds=1)
    sweep = partial(sweep_unsettled_videos, app.state.config, app.state.container, now=later, limit=limit)
    portal = client.portal
    assert portal is not None
    return portal.call(sweep)


def _video_answers(**jobs: VideoJob | Exception) -> AsyncMock:
    """The provider's answer for each job id: the job, or the error asking about it raises."""

    async def retrieve(provider: Any, video_id: str, **kwargs: Any) -> VideoJob:
        answer = jobs[video_id]
        if isinstance(answer, Exception):
            raise answer
        return answer

    return AsyncMock(side_effect=retrieve)


@pytest.mark.parametrize(
    ("deployment_paid", "held", "swept"),
    [(False, None, False), (None, None, False), (None, VIDEO_ESTIMATE, True), (True, None, True)],
    ids=["locally-funded", "legacy-without-a-hold", "legacy-with-a-hold", "deployment-paid"],
)
def test_the_video_sweep_asks_only_about_jobs_the_deployment_paid_for(
    billed: tuple[TestClient, ModuleType],
    db_session_factory: Callable[[], Session],
    deployment_paid: bool | None,
    held: Decimal | None,
    swept: bool,
) -> None:
    client, _ = billed
    _price_video(client)
    key = _key(client)
    _start_video(client, key, "video_funded")
    with db_session_factory() as db:
        db.execute(
            update(VideoJobRecord)
            .where(VideoJobRecord.id == "video_funded")
            .values(deployment_paid=deployment_paid, held=held)
        )
        db.commit()
    asked = AsyncMock(return_value=_video("video_funded"))

    with patch("gateway.api.routes._video_settlement.aretrieve_video", new=asked):
        _sweep_videos(client)

    assert asked.called is swept


def test_a_stored_video_completion_is_charged_without_its_providers_credential(
    billed: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    """A provider disabled since the job completed no longer resolves, and the stored completion needs no call."""
    client, probe = billed
    _price_video(client)
    key = _key(client)
    _start_video(client, key, "video_stored")
    with db_session_factory() as db:
        db.execute(
            update(VideoJobRecord)
            .where(VideoJobRecord.id == "video_stored")
            .values(completed_at=datetime.now(UTC), completed_seconds=8, output_url="https://videos.example/v.mp4")
        )
        db.commit()
    module = "gateway.api.routes._video_settlement"
    unusable = AsyncMock(side_effect=RuntimeError("no credential serves this provider"))

    with (
        patch(f"{module}.resolve_provider_by_name", new=unusable),
        patch(f"{module}.aretrieve_video", new=AsyncMock()) as asked,
    ):
        settled = _sweep_videos(client)

    assert settled == 1
    unusable.assert_not_called()
    asked.assert_not_called()
    assert _charges(probe) == [VIDEO_ESTIMATE]
    assert probe.HELD["amount"] == 0


def test_a_video_the_sweep_keeps_failing_on_leaves_room_for_the_next(billed: tuple[TestClient, ModuleType]) -> None:
    client, probe = billed
    _price_video(client)
    key = _key(client)
    _start_video(client, key, "video_stuck")
    _start_video(client, key, "video_done")
    answers = _video_answers(
        video_stuck=RuntimeError("provider down"), video_done=_video("video_done", "completed", seconds=8)
    )

    with patch("gateway.api.routes._video_settlement.aretrieve_video", new=answers):
        first = _sweep_videos(client, limit=1)
        second = _sweep_videos(client, limit=1)

    assert (first, second) == (0, 1)
    assert [call.args[1] for call in answers.await_args_list] == ["video_stuck", "video_done"]
    assert _charges(probe) == [VIDEO_ESTIMATE]


def test_a_video_unread_for_days_is_still_charged_by_the_sweep(billed: tuple[TestClient, ModuleType]) -> None:
    """An outage longer than a day leaves a completed job eligible rather than past a window."""
    client, probe = billed
    _price_video(client)
    key = _key(client)
    _start_video(client, key, "video_late")
    completed = _video("video_late", "completed", seconds=8)

    with patch("gateway.api.routes._video_settlement.aretrieve_video", new=AsyncMock(return_value=completed)):
        settled = _sweep_videos(client, after=timedelta(days=3))

    assert settled == 1
    assert _charges(probe) == [VIDEO_ESTIMATE]


def test_a_video_the_sweep_cannot_settle_for_a_week_ends_uncharged(
    billed: tuple[TestClient, ModuleType],
    db_session_factory: Callable[[], Session],
    gateway_logs: pytest.LogCaptureFixture,
) -> None:
    client, probe = billed
    _price_video(client)
    key = _key(client)
    _start_video(client, key, "video_lost")
    forgotten = AsyncMock(side_effect=InvalidRequestError("no such job"))
    week = _video_settlement.GIVE_UP_AFTER

    with patch("gateway.api.routes._video_settlement.aretrieve_video", new=forgotten):
        within = _sweep_videos(client, after=week - timedelta(hours=1))
        ended = _sweep_videos(client, after=week)
        again = _sweep_videos(client, after=week)

    assert (within, ended, again) == (0, 1, 0)
    assert _charges(probe) == []
    with db_session_factory() as db:
        assert db.scalar(select(VideoJobRecord.ended_at).where(VideoJobRecord.id == "video_lost")) is not None
    assert any("video_lost" in record.getMessage() for record in gateway_logs.records if record.levelname == "ERROR")


def test_a_video_its_provider_forgot_is_charged_from_the_completion_its_record_kept(
    billed: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    """A provider that returned the video inline forgets the job; the stored completion still settles it."""
    client, probe = billed
    _price_video(client)
    key = _key(client)
    _start_video(client, key, "video_inline")
    with db_session_factory() as db:
        db.execute(
            update(VideoJobRecord)
            .where(VideoJobRecord.id == "video_inline")
            .values(completed_at=datetime.now(UTC), completed_seconds=8)
        )
        db.commit()
    forgotten = AsyncMock(side_effect=InvalidRequestError("no such job"))

    with patch("gateway.api.routes._video_settlement.aretrieve_video", new=forgotten):
        settled = _sweep_videos(client)

    assert settled == 1
    assert _charges(probe) == [VIDEO_ESTIMATE]


def test_a_video_its_provider_forgot_with_no_stored_completion_is_left_unsettled(
    billed: tuple[TestClient, ModuleType],
) -> None:
    client, probe = billed
    _price_video(client)
    key = _key(client)
    _start_video(client, key, "video_unknown")
    forgotten = AsyncMock(side_effect=InvalidRequestError("no such job"))

    with patch("gateway.api.routes._video_settlement.aretrieve_video", new=forgotten):
        settled = _sweep_videos(client)

    assert settled == 0
    assert _charges(probe) == []
    assert probe.HELD["amount"] == VIDEO_ESTIMATE


def test_a_video_start_whose_settle_fails_is_still_recorded_and_charged_on_its_read(
    billed: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    """A start whose settle failed is answered, so the job is recorded and its hold reaches the read.

    The provider rendered and the deployment paid for it. Answering the start with a 502 would
    leave the job unrecorded, its hold claimed, and nothing to charge: the read and the sweep both
    find jobs by record.
    """
    client, probe = billed
    _price_video(client)
    key = _key(client)
    attempts = 0

    async def first_settlement_fails(*args: Any, **kwargs: Any) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("settlement commit failed")
        await reconcile_reservation(*args, **kwargs)

    with patch("gateway.api.routes._passthrough.reconcile_reservation", new=first_settlement_fails):
        started, _ = _start_video(client, key, "video_settle_failed")

    assert started.status_code == status.HTTP_200_OK, started.text
    with db_session_factory() as db:
        assert db.scalar(select(VideoJobRecord.id).where(VideoJobRecord.id == "video_settle_failed")) is not None
    # Settled on the fallback, and the hold it kept is the job's, not the request's.
    assert probe.HELD["amount"] == VIDEO_ESTIMATE
    assert _charges(probe) == []

    read = _read_video(client, key, _video("video_settle_failed", "completed", seconds=8))

    assert read.status_code == status.HTTP_200_OK, read.text
    assert _charges(probe) == [VIDEO_ESTIMATE]
    assert probe.HELD["amount"] == 0
    # A start settles at zero, because its completion folds the real cost into the owner's spend.
    # Settling the start at its estimate too would count the render twice.
    assert _user(client)["spend"] == pytest.approx(float(VIDEO_ESTIMATE))
    with db_session_factory() as db:
        costs = db.scalars(select(UsageLog.cost).where(UsageLog.user_id == "billed").order_by(UsageLog.timestamp)).all()
    assert [cost for cost in costs if cost is not None] == [VIDEO_ESTIMATE]


def test_a_video_whose_charge_fails_on_a_read_is_refused_and_charged_on_the_next(
    billed: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    client, probe = billed
    _price_video(client)
    key = _key(client)
    _start_video(client, key, "video_retried")
    completed = _video("video_retried", "completed", seconds=8)

    probe.FAULTS.add("charge")
    refused = _read_video(client, key, completed)
    probe.FAULTS.discard("charge")

    assert refused.status_code == status.HTTP_503_SERVICE_UNAVAILABLE, refused.text
    assert _charges(probe) == []
    assert probe.HELD["amount"] == VIDEO_ESTIMATE
    with db_session_factory() as db:
        assert db.scalar(select(VideoJobRecord.accounted_at).where(VideoJobRecord.id == "video_retried")) is None

    read = _read_video(client, key, completed)

    assert read.status_code == status.HTTP_200_OK, read.text
    assert _charges(probe) == [VIDEO_ESTIMATE]
    assert probe.HELD["amount"] == 0


def test_a_video_whose_charge_fails_in_the_sweep_is_tried_again(billed: tuple[TestClient, ModuleType]) -> None:
    client, probe = billed
    _price_video(client)
    key = _key(client)
    _start_video(client, key, "video_sweep_retried")
    completed = _video("video_sweep_retried", "completed", seconds=8)

    with patch("gateway.api.routes._video_settlement.aretrieve_video", new=AsyncMock(return_value=completed)):
        probe.FAULTS.add("charge")
        failed = _sweep_videos(client)
        probe.FAULTS.discard("charge")
        settled = _sweep_videos(client)

    assert (failed, settled) == (0, 1)
    assert _charges(probe) == [VIDEO_ESTIMATE]
    assert probe.HELD["amount"] == 0


def test_a_completed_video_with_no_price_is_not_counted_as_settled_and_is_given_up_on(
    billed: tuple[TestClient, ModuleType],
    db_session_factory: Callable[[], Session],
    gateway_logs: pytest.LogCaptureFixture,
) -> None:
    client, probe = billed
    _price_video(client)
    key = _key(client)
    _start_video(client, key, "video_unpriced")
    removed = client.delete(f"{API_ROOT}/pricing/{VIDEO_MODEL}", headers=MASTER)
    assert removed.status_code == status.HTTP_204_NO_CONTENT, removed.text
    completed = _video("video_unpriced", "completed", seconds=8)
    week = _video_settlement.GIVE_UP_AFTER

    with patch("gateway.api.routes._video_settlement.aretrieve_video", new=AsyncMock(return_value=completed)):
        unpriced = _sweep_videos(client)
        ended = _sweep_videos(client, after=week)

    assert (unpriced, ended) == (0, 1)
    assert _charges(probe) == []
    with db_session_factory() as db:
        assert db.scalar(select(VideoJobRecord.ended_at).where(VideoJobRecord.id == "video_unpriced")) is not None
    assert any(
        "video_unpriced" in record.getMessage() for record in gateway_logs.records if record.levelname == "ERROR"
    )


def _locally_configured(module: str) -> Any:
    """``resolve_provider_by_name`` as it answers once an operator names the provider as a local instance."""
    real = getattr(sys.modules[module], "resolve_provider_by_name")

    async def resolve(*args: Any, **kwargs: Any) -> tuple[Any, dict[str, Any], bool]:
        impl, provider_kwargs, _ = await real(*args, **kwargs)
        return impl, provider_kwargs, False

    return patch(f"{module}.resolve_provider_by_name", new=resolve)


def test_a_video_is_charged_as_its_start_was_funded_after_its_provider_turns_local(
    billed: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    client, probe = billed
    _price_video(client)
    key = _key(client)
    _start_video(client, key, "video_relocated")
    with db_session_factory() as db:
        assert db.scalar(select(VideoJobRecord.deployment_paid).where(VideoJobRecord.id == "video_relocated")) is True

    module = "gateway.api.routes._video_settlement"
    completed = _video("video_relocated", "completed", seconds=8)
    with _locally_configured(module), patch(f"{module}.aretrieve_video", new=AsyncMock(return_value=completed)):
        settled = _sweep_videos(client)

    assert settled == 1
    assert _charges(probe) == [VIDEO_ESTIMATE]


def test_a_video_whose_record_cannot_be_written_keeps_its_hold_and_is_logged_for_reconciliation(
    billed: tuple[TestClient, ModuleType], gateway_logs: pytest.LogCaptureFixture
) -> None:
    client, probe = billed
    _price_video(client)
    key = _key(client)
    failure = OperationalError("INSERT INTO video_jobs VALUES ('sk-leak')", {}, Exception("sk-leak"))

    with patch(
        "gateway.repositories.inference.video_job_repository.VideoJobRepository.add", new=AsyncMock(side_effect=failure)
    ):
        started, _ = _start_video(client, key, "video_unrecorded")

    assert started.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR, started.text
    assert [entry[0] for entry in probe.HOLDS] == ["hold"]
    assert probe.HELD["amount"] == VIDEO_ESTIMATE
    [logged] = [record.getMessage() for record in gateway_logs.records if "video_unrecorded" in record.getMessage()]
    assert str(VIDEO_ESTIMATE) in logged
    assert "sk-leak" not in logged


class _SupportsBatch:
    SUPPORTS_BATCH = True


def test_a_batch_on_a_deployment_paid_credential_is_refused_without_funds(
    billed: tuple[TestClient, ModuleType],
) -> None:
    client, probe = billed
    key = _key(client)
    probe.FUNDS["available"] = Decimal("0")
    body = {
        "model": "openai:gpt-4o",
        "requests": [{"custom_id": "r1", "body": {"messages": [{"role": "user", "content": "Hi"}]}}],
    }

    with (
        patch("gateway.api.routes.batches.AnyLLM.get_provider_class", return_value=_SupportsBatch),
        patch("gateway.api.routes.batches.acreate_batch", new=AsyncMock(spec=Batch)) as create,
    ):
        response = client.post(f"{API_ROOT}/batches", json=body, headers=_auth(key))

    assert response.status_code == status.HTTP_402_PAYMENT_REQUIRED, response.text
    assert response.headers[ERROR_CODE_HEADER] == INSUFFICIENT_FUNDS
    create.assert_not_called()


def test_an_unpriced_deployment_paid_batch_is_refused_even_on_a_budget_exempt_key(
    billed_strict: tuple[TestClient, ModuleType],
) -> None:
    """The deployment pays the provider whatever the key's budget says, so its results owe a price."""
    client, probe = billed_strict
    key = _key(client, exempt=True)

    response, create = _create_batch(client, key, "batch_unpriced")

    assert response.status_code == status.HTTP_402_PAYMENT_REQUIRED, response.text
    assert response.headers[ERROR_CODE_HEADER] == PRICING_REQUIRED
    create.assert_not_called()
    assert probe.HOLDS == []


def test_an_unpriced_deployment_paid_batch_is_refused_for_its_price_before_its_funds(
    billed_strict: tuple[TestClient, ModuleType],
) -> None:
    """Adding funds would not let it through, so the refusal names the price."""
    client, probe = billed_strict
    key = _key(client)
    probe.FUNDS["available"] = Decimal("0")

    response, create = _create_batch(client, key, "batch_unpriced")

    assert response.status_code == status.HTTP_402_PAYMENT_REQUIRED, response.text
    assert response.headers[ERROR_CODE_HEADER] == PRICING_REQUIRED
    assert "require_funds_on_deposit" not in [gate for gate, _ in probe.GATES]
    create.assert_not_called()


def test_a_deployment_paid_batch_on_a_per_request_rate_is_refused(billed: tuple[TestClient, ModuleType]) -> None:
    """Its lines would be settled as tokens at a per-request rate, so it is refused even with require_pricing off."""
    client, probe = billed
    priced = client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": "openai:gpt-4o",
            "input_price_per_million": 0.01,
            "output_price_per_million": 0.0,
            "unit": "request",
        },
        headers=MASTER,
    )
    assert priced.status_code == status.HTTP_200_OK, priced.text
    key = _key(client)

    response, create = _create_batch(client, key, "batch_per_request")

    assert response.status_code == status.HTTP_402_PAYMENT_REQUIRED, response.text
    assert "is priced per request" in response.json()["detail"]
    create.assert_not_called()
    assert probe.HOLDS == []


def _batch(
    batch_id: str,
    batch_status: Literal["validating", "in_progress", "completed", "failed", "cancelled", "expired"] = "validating",
    *,
    total: int = 1,
    completed: int = 0,
) -> Batch:
    return Batch(
        id=batch_id,
        completion_window="24h",
        created_at=1714502400,
        endpoint="/v1/chat/completions",
        input_file_id="file-1",
        object="batch",
        status=batch_status,
        request_counts=BatchRequestCounts(total=total, completed=completed, failed=0),
    )


def _create_batch(client: TestClient, key: dict[str, Any], batch_id: str, *, lines: int = 1) -> tuple[Any, AsyncMock]:
    body = {
        "model": "openai:gpt-4o",
        "requests": [
            {"custom_id": f"r{n}", "body": {"messages": [{"role": "user", "content": "Hi"}]}} for n in range(lines)
        ],
    }
    create = AsyncMock(return_value=_batch(batch_id))
    with (
        patch("gateway.api.routes.batches.AnyLLM.get_provider_class", return_value=_SupportsBatch),
        patch("gateway.api.routes.batches.acreate_batch", new=create),
    ):
        response = client.post(f"{API_ROOT}/batches", json=body, headers=_auth(key))
    return response, create


def _batch_results() -> BatchResult:
    return BatchResult(results=[BatchResultItem(custom_id="r0", result=_completion("gpt-4o"), error=None)])


def _held(probe: ModuleType) -> Decimal:
    return cast(Decimal, probe.HELD["amount"])


def test_a_deployment_paid_batch_holds_its_estimate_until_its_results_are_charged(
    billed: tuple[TestClient, ModuleType],
) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)

    created, _ = _create_batch(client, key, "batch_held")

    assert created.status_code == status.HTTP_200_OK, created.text
    assert [entry[0] for entry in probe.HOLDS] == ["hold"]
    assert _held(probe) > 0
    assert _charges(probe) == []

    with (
        patch(
            "gateway.api.routes.batches.aretrieve_batch", new=AsyncMock(return_value=_batch("batch_held", "completed"))
        ),
        patch("gateway.api.routes.batches.aretrieve_batch_results", new=AsyncMock(return_value=_batch_results())),
    ):
        read = client.get(f"{API_ROOT}/batches/batch_held/results?provider=openai", headers=_auth(key))

    assert read.status_code == status.HTTP_200_OK, read.text
    assert probe.HOLDS[-1][0] == "release"
    assert _held(probe) == 0
    assert _charges(probe) == [COST]


def test_a_batch_line_asking_for_an_enormous_number_of_choices_is_answered(
    billed: tuple[TestClient, ModuleType],
) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)
    body = {
        "model": "openai:gpt-4o",
        "requests": [{"custom_id": "r0", "body": {"messages": [{"role": "user", "content": "Hi"}], "n": 10**30}}],
    }

    with (
        patch("gateway.api.routes.batches.AnyLLM.get_provider_class", return_value=_SupportsBatch),
        patch("gateway.api.routes.batches.acreate_batch", new=AsyncMock(return_value=_batch("batch_many"))),
    ):
        response = client.post(f"{API_ROOT}/batches", json=body, headers=_auth(key))

    assert response.status_code < status.HTTP_500_INTERNAL_SERVER_ERROR, response.text
    if response.status_code != status.HTTP_200_OK:
        assert _held(probe) == 0
        assert _user(client)["reserved"] == pytest.approx(0.0)


def test_batches_created_together_cannot_all_pass_on_the_same_funds(billed: tuple[TestClient, ModuleType]) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)
    _create_batch(client, key, "batch_first")
    # Room for half of another batch like the first.
    probe.FUNDS["available"] = _held(probe) * Decimal("1.5")

    second, create = _create_batch(client, key, "batch_second")

    assert second.status_code == status.HTTP_402_PAYMENT_REQUIRED, second.text
    assert second.headers[ERROR_CODE_HEADER] == INSUFFICIENT_FUNDS
    create.assert_not_called()


def _sweep_batches(client: TestClient, *, after: timedelta = _batch_settlement.SETTLE_AFTER, limit: int = 20) -> int:
    app = cast(FastAPI, client.app)
    later = datetime.now(UTC) + after + timedelta(seconds=1)
    sweep = partial(
        _batch_settlement.sweep_unsettled_batches, app.state.config, app.state.container, now=later, limit=limit
    )
    portal = client.portal
    assert portal is not None
    return portal.call(sweep)


def test_a_batch_nobody_reads_back_is_charged_by_the_settlement_sweep(billed: tuple[TestClient, ModuleType]) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)
    _create_batch(client, key, "batch_unread")
    module = "gateway.api.routes._batch_settlement"

    with patch(f"{module}.aretrieve_batch", new=AsyncMock(return_value=_batch("batch_unread", "in_progress"))):
        running = _sweep_batches(client)
    with (
        patch(f"{module}.aretrieve_batch", new=AsyncMock(return_value=_batch("batch_unread", "completed"))),
        patch(f"{module}.aretrieve_batch_results", new=AsyncMock(return_value=_batch_results())),
    ):
        settled = _sweep_batches(client)
        settled_again = _sweep_batches(client)

    assert (running, settled, settled_again) == (0, 1, 0)
    assert _charges(probe) == [COST]
    assert _held(probe) == 0


BATCHES = "gateway.api.routes._batch_settlement"


def _no_results(batch_id: str) -> AsyncMock:
    """What any-llm answers for the results of a batch its provider stopped."""
    return AsyncMock(side_effect=BatchNotCompleteError(batch_id=batch_id, status="cancelled"))


def _estimate(make_session: Callable[[], Session], batch_id: str) -> Decimal:
    with make_session() as db:
        estimate = db.scalar(select(BatchRecord.estimate).where(BatchRecord.id == batch_id))
    assert estimate is not None
    return estimate


def test_a_cancelled_batch_is_charged_the_share_of_its_estimate_its_finished_lines_come_to(
    billed: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    """The provider billed the lines it finished, and returns no results for a batch it stopped."""
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)
    _create_batch(client, key, "batch_cancelled", lines=2)
    assert _estimate(db_session_factory, "batch_cancelled") == _held(probe)
    stopped = _batch("batch_cancelled", "cancelled", total=2, completed=1)

    with (
        patch(f"{BATCHES}.aretrieve_batch", new=AsyncMock(return_value=stopped)),
        patch(f"{BATCHES}.aretrieve_batch_results", new=_no_results("batch_cancelled")),
    ):
        settled = _sweep_batches(client)

    assert settled == 1
    assert _charges(probe) == [(_estimate(db_session_factory, "batch_cancelled") / 2).quantize(Decimal("0.000001"))]
    assert _held(probe) == 0


def test_a_cancelled_plan_funded_batch_is_still_charged_its_finished_share(
    billed: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    """A plan holds nothing for a batch, and the lines its provider finished still cost the deployment."""
    client, probe = billed
    probe.FUNDING["plan"] = True
    _price(client, "openai:gpt-4o")
    key = _key(client)
    _create_batch(client, key, "batch_planned", lines=2)
    assert _held(probe) == 0
    stopped = _batch("batch_planned", "expired", total=2, completed=1)

    with (
        patch(f"{BATCHES}.aretrieve_batch", new=AsyncMock(return_value=stopped)),
        patch(f"{BATCHES}.aretrieve_batch_results", new=_no_results("batch_planned")),
    ):
        settled = _sweep_batches(client)

    assert settled == 1
    assert _charges(probe) == [(_estimate(db_session_factory, "batch_planned") / 2).quantize(Decimal("0.000001"))]


def test_a_cancelled_batch_whose_charge_fails_is_tried_again(
    billed: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)
    _create_batch(client, key, "batch_retried", lines=2)
    estimate = _estimate(db_session_factory, "batch_retried")
    stopped = _batch("batch_retried", "cancelled", total=2, completed=1)

    with (
        patch(f"{BATCHES}.aretrieve_batch", new=AsyncMock(return_value=stopped)),
        patch(f"{BATCHES}.aretrieve_batch_results", new=_no_results("batch_retried")),
    ):
        probe.FAULTS.add("charge")
        failed = _sweep_batches(client)
        with db_session_factory() as db:
            record = db.get(BatchRecord, "batch_retried")
            assert record is not None
            assert (record.ended_at, record.held) == (None, estimate)
        probe.FAULTS.discard("charge")
        settled = _sweep_batches(client)

    assert (failed, settled) == (0, 1)
    assert _charges(probe) == [(estimate / 2).quantize(Decimal("0.000001"))]


def test_a_cancelled_batch_whose_provider_returns_its_finished_results_is_charged_their_usage(
    billed: tuple[TestClient, ModuleType],
) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)
    _create_batch(client, key, "batch_partial", lines=2)
    stopped = _batch("batch_partial", "cancelled", total=2, completed=1)

    with (
        patch(f"{BATCHES}.aretrieve_batch", new=AsyncMock(return_value=stopped)),
        patch(f"{BATCHES}.aretrieve_batch_results", new=AsyncMock(return_value=_batch_results())),
    ):
        settled = _sweep_batches(client)

    assert settled == 1
    assert _charges(probe) == [COST]
    assert _held(probe) == 0


def test_an_expired_batch_is_charged_the_usage_of_the_lines_its_output_file_holds(
    billed: tuple[TestClient, ModuleType],
) -> None:
    """any-llm refuses an expired batch's results, while OpenAI keeps the lines it finished in its output file."""
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)
    _create_batch(client, key, "batch_expired", lines=2)
    stopped = _batch("batch_expired", "expired", total=2, completed=1).model_copy(update={"output_file_id": "file-out"})
    line = {"custom_id": "r0", "response": {"status_code": 200, "body": _completion("gpt-4o").model_dump()}}
    downloaded: list[str] = []

    @asynccontextmanager
    async def output_file(
        self: OpenaiProvider, file_id: str, *, chunk_size: int, **kwargs: Any
    ) -> AsyncIterator[AsyncFileDownload]:
        downloaded.append(file_id)

        async def chunks() -> AsyncIterator[bytes]:
            yield json.dumps(line).encode() + b"\n"

        yield AsyncFileDownload(status_code=200, headers={}, chunks=chunks())

    with (
        patch(f"{BATCHES}.aretrieve_batch", new=AsyncMock(return_value=stopped)),
        patch(f"{BATCHES}.aretrieve_batch_results", new=_no_results("batch_expired")),
        patch.object(OpenaiProvider, "_adownload_file", output_file),
    ):
        settled = _sweep_batches(client)

    assert settled == 1
    assert downloaded == ["file-out"]
    assert _charges(probe) == [COST]
    assert _held(probe) == 0


def test_a_stopped_batch_with_finished_lines_and_no_estimate_stays_unsettled_until_the_give_up(
    billed: tuple[TestClient, ModuleType],
    db_session_factory: Callable[[], Session],
    gateway_logs: pytest.LogCaptureFixture,
) -> None:
    """A batch recorded before its estimate was kept has nothing to price its finished lines by yet."""
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)
    _create_batch(client, key, "batch_unestimated", lines=2)
    with db_session_factory() as db:
        db.execute(update(BatchRecord).where(BatchRecord.id == "batch_unestimated").values(estimate=None))
        db.commit()
    stopped = _batch("batch_unestimated", "cancelled", total=2, completed=1)
    week = _batch_settlement.GIVE_UP_AFTER

    with (
        patch(f"{BATCHES}.aretrieve_batch", new=AsyncMock(return_value=stopped)),
        patch(f"{BATCHES}.aretrieve_batch_results", new=_no_results("batch_unestimated")),
    ):
        unsettled = _sweep_batches(client)
        with db_session_factory() as db:
            assert db.scalar(select(BatchRecord.ended_at).where(BatchRecord.id == "batch_unestimated")) is None
        ended = _sweep_batches(client, after=week)

    assert (unsettled, ended) == (0, 1)
    assert _charges(probe) == []
    assert any(
        "batch_unestimated" in record.getMessage() for record in gateway_logs.records if record.levelname == "ERROR"
    )


def test_a_stopped_batch_with_no_finished_line_and_no_estimate_ends_at_once(
    billed: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)
    _create_batch(client, key, "batch_unestimated_idle", lines=2)
    with db_session_factory() as db:
        db.execute(update(BatchRecord).where(BatchRecord.id == "batch_unestimated_idle").values(estimate=None))
        db.commit()
    stopped = _batch("batch_unestimated_idle", "cancelled", total=2, completed=0)

    with (
        patch(f"{BATCHES}.aretrieve_batch", new=AsyncMock(return_value=stopped)),
        patch(f"{BATCHES}.aretrieve_batch_results", new=_no_results("batch_unestimated_idle")),
    ):
        settled = _sweep_batches(client)

    assert settled == 1
    assert _charges(probe) == []
    assert _held(probe) == 0


def test_a_completed_batch_with_no_price_is_not_counted_as_settled(
    billed: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    client, probe = billed
    key = _key(client)
    _create_batch(client, key, "batch_unpriced")

    with (
        patch(f"{BATCHES}.aretrieve_batch", new=AsyncMock(return_value=_batch("batch_unpriced", "completed"))),
        patch(f"{BATCHES}.aretrieve_batch_results", new=AsyncMock(return_value=_batch_results())),
    ):
        settled = _sweep_batches(client)

    assert settled == 0
    assert _charges(probe) == []
    with db_session_factory() as db:
        assert db.scalar(select(BatchRecord.results_accounted_at).where(BatchRecord.id == "batch_unpriced")) is None


@pytest.mark.parametrize(
    ("deployment_paid", "keeps_estimate", "swept"),
    [(False, False, False), (None, False, False), (None, True, True), (True, False, True)],
    ids=["locally-funded", "legacy-without-an-estimate", "legacy-with-an-estimate", "deployment-paid"],
)
def test_the_batch_sweep_asks_only_about_batches_the_deployment_paid_for(
    billed: tuple[TestClient, ModuleType],
    db_session_factory: Callable[[], Session],
    deployment_paid: bool | None,
    keeps_estimate: bool,
    swept: bool,
) -> None:
    client, _ = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)
    _create_batch(client, key, "batch_funded")
    with db_session_factory() as db:
        db.execute(
            update(BatchRecord)
            .where(BatchRecord.id == "batch_funded")
            .values(deployment_paid=deployment_paid, held=None, estimate=Decimal("1") if keeps_estimate else None)
        )
        db.commit()
    asked = AsyncMock(return_value=_batch("batch_funded", "in_progress"))

    with patch(f"{BATCHES}.aretrieve_batch", new=asked):
        _sweep_batches(client)

    assert asked.called is swept


def test_a_batch_the_sweep_keeps_failing_on_leaves_room_for_the_next(billed: tuple[TestClient, ModuleType]) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)
    _create_batch(client, key, "batch_stuck")
    _create_batch(client, key, "batch_done")

    async def retrieve(provider: Any, batch_id: str, **kwargs: Any) -> Batch:
        if batch_id == "batch_stuck":
            raise RuntimeError("provider down")
        return _batch(batch_id, "completed")

    asked = AsyncMock(side_effect=retrieve)
    with (
        patch(f"{BATCHES}.aretrieve_batch", new=asked),
        patch(f"{BATCHES}.aretrieve_batch_results", new=AsyncMock(return_value=_batch_results())),
    ):
        first = _sweep_batches(client, limit=1)
        second = _sweep_batches(client, limit=1)

    assert (first, second) == (0, 1)
    assert [call.args[1] for call in asked.await_args_list] == ["batch_stuck", "batch_done"]
    assert _charges(probe) == [COST]


def test_a_batch_unread_for_days_is_still_charged_by_the_sweep(billed: tuple[TestClient, ModuleType]) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)
    _create_batch(client, key, "batch_late")

    with (
        patch(f"{BATCHES}.aretrieve_batch", new=AsyncMock(return_value=_batch("batch_late", "completed"))),
        patch(f"{BATCHES}.aretrieve_batch_results", new=AsyncMock(return_value=_batch_results())),
    ):
        settled = _sweep_batches(client, after=timedelta(days=3))

    assert settled == 1
    assert _charges(probe) == [COST]


def test_a_batch_the_sweep_cannot_settle_for_a_week_ends_uncharged(
    billed: tuple[TestClient, ModuleType],
    db_session_factory: Callable[[], Session],
    gateway_logs: pytest.LogCaptureFixture,
) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)
    _create_batch(client, key, "batch_lost")
    week = _batch_settlement.GIVE_UP_AFTER

    with patch(f"{BATCHES}.aretrieve_batch", new=AsyncMock(side_effect=RuntimeError("no such batch"))):
        within = _sweep_batches(client, after=week - timedelta(hours=1))
        ended = _sweep_batches(client, after=week)
        again = _sweep_batches(client, after=week)

    assert (within, ended, again) == (0, 1, 0)
    assert _charges(probe) == []
    with db_session_factory() as db:
        assert db.scalar(select(BatchRecord.ended_at).where(BatchRecord.id == "batch_lost")) is not None
    assert any("batch_lost" in record.getMessage() for record in gateway_logs.records if record.levelname == "ERROR")


def test_a_failed_batch_gives_its_hold_back_uncharged(billed: tuple[TestClient, ModuleType]) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)
    _create_batch(client, key, "batch_failed")

    with patch(
        "gateway.api.routes._batch_settlement.aretrieve_batch",
        new=AsyncMock(return_value=_batch("batch_failed", "failed")),
    ):
        settled = _sweep_batches(client)

    assert settled == 1
    assert _charges(probe) == []
    assert _held(probe) == 0


def test_a_batch_whose_hold_does_not_commit_is_not_created(billed: tuple[TestClient, ModuleType]) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)

    with patch("gateway.api.routes.batches.release_session", new=_commit_fails):
        response, create = _create_batch(client, key, "batch_uncommitted")

    assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE, response.text
    create.assert_not_called()
    # Placed and never landed, so its release lands nothing.
    assert [entry[0] for entry in probe.HOLDS] == ["hold", "release"]
    assert probe.HOLDS[-1][-1] == "nothing held"
    assert _held(probe) == 0
    assert _user(client)["reserved"] == pytest.approx(0.0)


def test_a_batch_whose_hold_commit_is_unconfirmed_is_not_created_and_its_hold_is_ended(
    billed: tuple[TestClient, ModuleType], gateway_logs: pytest.LogCaptureFixture
) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)

    with patch("gateway.api.routes.batches.release_session", new=_commit_lands_then_fails):
        response, create = _create_batch(client, key, "batch_unconfirmed")

    assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE, response.text
    create.assert_not_called()
    assert [entry[0] for entry in probe.HOLDS] == ["hold", "release"]
    assert _held(probe) == 0
    assert _user(client)["reserved"] == pytest.approx(0.0)
    assert any("may not have committed" in record.getMessage() for record in gateway_logs.records)


def _read_batch_results(client: TestClient, key: dict[str, Any], batch: Batch, result: BatchResult) -> Any:
    with (
        patch("gateway.api.routes.batches.aretrieve_batch", new=AsyncMock(return_value=batch)),
        patch("gateway.api.routes.batches.aretrieve_batch_results", new=AsyncMock(return_value=result)),
    ):
        return client.get(f"{API_ROOT}/batches/{batch.id}/results?provider=openai", headers=_auth(key))


def test_a_batch_whose_charge_fails_on_a_results_read_is_refused_and_charged_on_the_next(
    billed: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)
    _create_batch(client, key, "batch_read_retried")
    held = _held(probe)
    completed = _batch("batch_read_retried", "completed")

    probe.FAULTS.add("charge")
    refused = _read_batch_results(client, key, completed, _batch_results())
    probe.FAULTS.discard("charge")

    assert refused.status_code == status.HTTP_503_SERVICE_UNAVAILABLE, refused.text
    assert _charges(probe) == []
    assert _held(probe) == held
    with db_session_factory() as db:
        record = db.get(BatchRecord, "batch_read_retried")
        assert record is not None
        assert (record.results_accounted_at, record.held) == (None, held)
        assert db.scalars(select(UsageLog).where(UsageLog.endpoint == "/v1/batches/results")).all() == []

    read = _read_batch_results(client, key, completed, _batch_results())

    assert read.status_code == status.HTTP_200_OK, read.text
    assert _charges(probe) == [COST]
    assert _held(probe) == 0


def test_a_completed_batch_whose_charge_fails_in_the_sweep_is_tried_again(
    billed: tuple[TestClient, ModuleType],
) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)
    _create_batch(client, key, "batch_sweep_retried")

    with (
        patch(f"{BATCHES}.aretrieve_batch", new=AsyncMock(return_value=_batch("batch_sweep_retried", "completed"))),
        patch(f"{BATCHES}.aretrieve_batch_results", new=AsyncMock(return_value=_batch_results())),
    ):
        probe.FAULTS.add("charge")
        failed = _sweep_batches(client)
        probe.FAULTS.discard("charge")
        settled = _sweep_batches(client)

    assert (failed, settled) == (0, 1)
    assert _charges(probe) == [COST]
    assert _held(probe) == 0
    assert _user(client)["spend"] == pytest.approx(float(COST))


def test_a_cancelled_batch_charged_its_share_is_not_charged_again_by_a_later_results_read(
    billed: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    """Once ended, the batch's results are served and never accounted: its finished share was already charged."""
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)
    _create_batch(client, key, "batch_ended_then_read", lines=2)
    stopped = _batch("batch_ended_then_read", "cancelled", total=2, completed=1)
    with (
        patch(f"{BATCHES}.aretrieve_batch", new=AsyncMock(return_value=stopped)),
        patch(f"{BATCHES}.aretrieve_batch_results", new=_no_results("batch_ended_then_read")),
    ):
        _sweep_batches(client)
    share = _charges(probe)

    read = _read_batch_results(client, key, stopped, _batch_results())

    assert read.status_code == status.HTTP_200_OK, read.text
    assert [item["custom_id"] for item in read.json()["results"]] == ["r0"]
    assert _charges(probe) == share
    with db_session_factory() as db:
        assert (
            db.scalar(select(BatchRecord.results_accounted_at).where(BatchRecord.id == "batch_ended_then_read")) is None
        )


def test_a_cancelled_batchs_charge_is_recorded_and_folded_into_its_owners_spend(
    billed: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)
    _create_batch(client, key, "batch_folded", lines=2)
    stopped = _batch("batch_folded", "expired", total=2, completed=1)

    with (
        patch(f"{BATCHES}.aretrieve_batch", new=AsyncMock(return_value=stopped)),
        patch(f"{BATCHES}.aretrieve_batch_results", new=_no_results("batch_folded")),
    ):
        _sweep_batches(client)

    [share] = _charges(probe)
    with db_session_factory() as db:
        rows = db.scalars(select(UsageLog).where(UsageLog.endpoint == "/v1/batches/results")).all()
    assert [(row.cost, row.user_id, row.deployment_paid, row.counts_toward_budget) for row in rows] == [
        (share, "billed", True, True)
    ]
    assert _user(client)["spend"] == pytest.approx(float(share))


def _uncounted(batch: Batch) -> Batch:
    """The batch as an adapter reports it with no request counts, as Together's can for a cancelled one."""
    return batch.model_copy(update={"request_counts": None})


def test_a_stopped_batch_whose_provider_counts_no_finished_line_ends_uncharged(
    billed: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)
    _create_batch(client, key, "batch_none_done", lines=2)
    stopped = _batch("batch_none_done", "cancelled", total=0, completed=0)

    with (
        patch(f"{BATCHES}.aretrieve_batch", new=AsyncMock(return_value=stopped)),
        patch(f"{BATCHES}.aretrieve_batch_results", new=_no_results("batch_none_done")),
    ):
        settled = _sweep_batches(client)

    assert settled == 1
    assert _charges(probe) == []
    assert _held(probe) == 0
    with db_session_factory() as db:
        assert db.scalar(select(BatchRecord.ended_at).where(BatchRecord.id == "batch_none_done")) is not None


def test_a_stopped_batch_whose_provider_gives_no_counts_stays_unsettled_until_the_give_up(
    billed: tuple[TestClient, ModuleType],
    db_session_factory: Callable[[], Session],
    gateway_logs: pytest.LogCaptureFixture,
) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)
    _create_batch(client, key, "batch_uncounted", lines=2)
    stopped = _uncounted(_batch("batch_uncounted", "cancelled"))
    week = _batch_settlement.GIVE_UP_AFTER

    with (
        patch(f"{BATCHES}.aretrieve_batch", new=AsyncMock(return_value=stopped)),
        patch(f"{BATCHES}.aretrieve_batch_results", new=_no_results("batch_uncounted")),
    ):
        unsettled = _sweep_batches(client)
        with db_session_factory() as db:
            assert db.scalar(select(BatchRecord.ended_at).where(BatchRecord.id == "batch_uncounted")) is None
        ended = _sweep_batches(client, after=week)

    assert (unsettled, ended) == (0, 1)
    assert _charges(probe) == []
    assert any(
        "batch_uncounted" in record.getMessage() for record in gateway_logs.records if record.levelname == "ERROR"
    )


def test_an_unpriced_batch_of_an_exempt_key_on_a_deployment_paid_credential_stays_unsettled(
    billed: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    """Exempt from budgets is not exempt from the deployment's charge: a price set later still charges it."""
    client, probe = billed
    key = _key(client, exempt=True)
    _create_batch(client, key, "batch_exempt_unpriced")
    completed = _batch("batch_exempt_unpriced", "completed")

    with (
        patch(f"{BATCHES}.aretrieve_batch", new=AsyncMock(return_value=completed)),
        patch(f"{BATCHES}.aretrieve_batch_results", new=AsyncMock(return_value=_batch_results())),
    ):
        unpriced = _sweep_batches(client)
        with db_session_factory() as db:
            accounted = db.scalar(
                select(BatchRecord.results_accounted_at).where(BatchRecord.id == "batch_exempt_unpriced")
            )
        _price(client, "openai:gpt-4o")
        settled = _sweep_batches(client)

    assert (unpriced, accounted, settled) == (0, None, 1)
    assert _charges(probe) == [COST]


def test_a_batch_is_charged_as_its_creation_was_funded_after_its_provider_turns_local(
    billed: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)
    _create_batch(client, key, "batch_relocated")
    with db_session_factory() as db:
        assert db.scalar(select(BatchRecord.deployment_paid).where(BatchRecord.id == "batch_relocated")) is True

    with (
        _locally_configured(BATCHES),
        patch(f"{BATCHES}.aretrieve_batch", new=AsyncMock(return_value=_batch("batch_relocated", "completed"))),
        patch(f"{BATCHES}.aretrieve_batch_results", new=AsyncMock(return_value=_batch_results())),
    ):
        settled = _sweep_batches(client)

    assert settled == 1
    assert _charges(probe) == [COST]


def test_a_batch_whose_input_file_cannot_be_written_gives_its_hold_back(
    billed: tuple[TestClient, ModuleType],
) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)
    refund = AsyncMock()

    with (
        patch("gateway.api.routes.batches.tempfile.NamedTemporaryFile", side_effect=OSError("disk full")),
        patch("gateway.api.routes.batches.refund_reservation", new=refund),
    ):
        response, create = _create_batch(client, key, "batch_no_input")

    assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR, response.text
    create.assert_not_called()
    assert [entry[0] for entry in probe.HOLDS] == ["hold", "release"]
    assert _held(probe) == 0
    refund.assert_awaited_once()


def test_a_batch_create_cancelled_before_the_provider_answers_gives_its_hold_back(
    billed: tuple[TestClient, ModuleType],
) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)
    refund = AsyncMock()
    body = {"model": "openai:gpt-4o", "requests": [{"custom_id": "r0", "body": {"messages": []}}]}

    with (
        patch("gateway.api.routes.batches.AnyLLM.get_provider_class", return_value=_SupportsBatch),
        patch("gateway.api.routes.batches.acreate_batch", new=AsyncMock(side_effect=asyncio.CancelledError)),
        patch("gateway.api.routes.batches.refund_reservation", new=refund),
        pytest.raises((asyncio.CancelledError, concurrent.futures.CancelledError)),
    ):
        client.post(f"{API_ROOT}/batches", json=body, headers=_auth(key))

    assert [entry[0] for entry in probe.HOLDS] == ["hold", "release"]
    assert _held(probe) == 0
    refund.assert_awaited_once()


def test_a_batch_whose_record_cannot_be_written_keeps_its_hold_and_is_logged_for_reconciliation(
    billed: tuple[TestClient, ModuleType], gateway_logs: pytest.LogCaptureFixture
) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key = _key(client)

    with patch("gateway.api.routes.batches.record_batch", new=AsyncMock(return_value=False)):
        response, _ = _create_batch(client, key, "batch_unrecorded")

    assert response.status_code == status.HTTP_200_OK, response.text
    assert [entry[0] for entry in probe.HOLDS] == ["hold"]
    held = _held(probe)
    assert held > 0
    [logged] = [record.getMessage() for record in gateway_logs.records if "batch_unrecorded" in record.getMessage()]
    assert str(held) in logged


# A gateway-run tool is charged by whose account ran it, whoever paid for the model call.
# $1,000 per million requests: one search costs $0.001.
SEARCH_COST = Decimal("0.001")


def _search_round(model: str) -> ChatCompletion:
    """A model turn that asks the gateway to search."""
    call = ChatCompletionMessageFunctionToolCall(
        id="call_1", type="function", function=Function(name="web_search", arguments='{"query": "otari"}')
    )
    message = ChatCompletionMessage(role="assistant", content=None, tool_calls=[call])
    return ChatCompletion(
        id="chatcmpl-search",
        object="chat.completion",
        created=0,
        model=model,
        choices=[Choice(index=0, message=message, finish_reason="tool_calls")],
        # A copy: the tool loop adds each round's usage onto the first round's in place.
        usage=USAGE.model_copy(),
    )


def _chat_with_search(client: TestClient, key: dict[str, Any], model: str) -> tuple[Any, AsyncMock]:
    """A completion whose model searches once on the deployment's search tool, then answers."""
    bare = model.split(":", 1)[1]
    answer = _completion(bare)
    answer.usage = USAGE.model_copy()
    provider = AsyncMock(side_effect=[_search_round(bare), answer])
    with patch("gateway.services.mcp_loop.acompletion", new=provider):
        response = client.post(
            f"{API_ROOT}/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": "what is otari"}],
                "tools": [{"type": "otari_web_search"}],
            },
            headers=_auth(key),
        )
    return response, provider


def test_a_search_on_the_deployments_account_is_charged_beside_a_model_on_another_key(
    billed_in_loop_search: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    client, probe = billed_in_loop_search
    _price(client, "anthropic:claude-opus-4")
    price_fake_search(client, MASTER, per_million=1000.0)
    key = _key(client)

    response, provider = _chat_with_search(client, key, "anthropic:claude-opus-4")

    assert response.status_code == status.HTTP_200_OK, response.text
    assert {call.kwargs["api_key"] for call in provider.call_args_list} == {"sk-ant"}
    assert [gate for gate, _ in probe.GATES] == ["apply_due_credit", "require_funds_on_deposit"]
    assert probe.GATE_TOOLS == [frozenset({"otari:web_search"})]
    # The search alone: the model ran on the gateway's own key, which the organization's funds do not pay for.
    assert [(entry[0], entry[2]) for entry in probe.LEDGER] == [("charge", SEARCH_COST)]
    assert probe.TOOLS == [{"otari:web_search": ToolUse(calls=1, amount=SEARCH_COST)}]
    user = _user(client)
    assert user["spend"] == pytest.approx(float(2 * COST + SEARCH_COST))
    assert user["reserved"] == pytest.approx(0.0)
    assert _deployment_paid_flags(db_session_factory) == [False]


def test_a_search_on_the_deployments_account_is_refused_without_funds_before_the_model_is_called(
    billed_in_loop_search: tuple[TestClient, ModuleType],
) -> None:
    client, probe = billed_in_loop_search
    _price(client, "anthropic:claude-opus-4")
    price_fake_search(client, MASTER, per_million=1000.0)
    key = _key(client)
    probe.FUNDS["available"] = Decimal("0")

    response, provider = _chat_with_search(client, key, "anthropic:claude-opus-4")

    assert response.status_code == status.HTTP_402_PAYMENT_REQUIRED, response.text
    assert response.headers[ERROR_CODE_HEADER] == INSUFFICIENT_FUNDS
    # Named, so it reads apart from the refusal of a model the deployment pays for.
    assert response.json()["detail"] == (
        "Insufficient funds ($0.00) to serve this request. The gateway tool 'otari_web_search' runs on this "
        "deployment's account, which this organization's funds pay for. Add funds, or leave it out of tools[]."
    )
    provider.assert_not_called()
    assert probe.LEDGER == []
    assert _user(client)["reserved"] == pytest.approx(0.0)
    rows = client.get(f"{API_ROOT}/usage", params={"user_id": "billed"}, headers=MASTER).json()
    assert [(row["status"], row["status_code"], row["model"]) for row in rows] == [("error", 402, "otari:web_search")]


def _tool_reasons(client: TestClient, headers: dict[str, str]) -> dict[str, tuple[bool, str | None]]:
    response = client.get(f"{API_ROOT}/tools", headers=headers)
    assert response.status_code == status.HTTP_200_OK, response.text
    return {tool["id"]: (tool["available"], tool["reason"]) for tool in response.json()["data"]}


def test_tools_lists_a_search_on_the_deployments_account_as_unavailable_without_funds(
    billed_in_loop_search: tuple[TestClient, ModuleType],
) -> None:
    client, probe = billed_in_loop_search
    key = _key(client)

    assert _tool_reasons(client, _auth(key))["otari_web_search"] == (True, None)

    probe.FUNDS["available"] = Decimal("0")
    assert _tool_reasons(client, _auth(key))["otari_web_search"] == (False, "insufficient_funds")
    # A master key belongs to no organization the gate would read, so it gets the deployment's answer.
    assert _tool_reasons(client, MASTER)["otari_web_search"] == (True, None)
    # Listing grants no credit and refuses nothing, so it starts none of what a refusal starts.
    assert {gate for gate, _ in probe.GATES} == {"has_funds_on_deposit"}


def test_tools_lists_a_search_on_the_organizations_key_as_available_without_funds(
    billed_in_loop_search: tuple[TestClient, ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, probe = billed_in_loop_search
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    key = _key(client)
    created = client.post(
        f"{API_ROOT}/organizations/me/web-search-keys",
        json={"provider": "tavily", "name": "ours", "api_key": "tvly-ours"},
        headers=MASTER,
    )
    assert created.status_code == status.HTTP_201_CREATED, created.text
    starred = client.post(f"{API_ROOT}/organizations/me/web-search-keys/{created.json()['id']}/default", headers=MASTER)
    assert starred.status_code == status.HTTP_200_OK, starred.text
    probe.FUNDS["available"] = Decimal("0")

    assert _tool_reasons(client, _auth(key))["otari_web_search"] == (True, None)


def test_code_execution_on_a_key_the_organization_brought_is_refused_by_name_without_funds(
    billed_sandbox: tuple[TestClient, ModuleType],
) -> None:
    client, probe = billed_sandbox
    _price(client, "anthropic:claude-opus-4")
    key = _key(client)
    probe.FUNDS["available"] = Decimal("0")

    assert _tool_reasons(client, _auth(key))["otari_code_execution"] == (False, "insufficient_funds")
    with patch("gateway.services.mcp_loop.acompletion", new=AsyncMock()) as provider:
        response = client.post(
            f"{API_ROOT}/chat/completions",
            json={
                "model": "anthropic:claude-opus-4",
                "messages": [{"role": "user", "content": "compute 17*23"}],
                "tools": [{"type": "otari_code_execution"}],
            },
            headers=_auth(key),
        )

    assert response.status_code == status.HTTP_402_PAYMENT_REQUIRED, response.text
    assert response.headers[ERROR_CODE_HEADER] == INSUFFICIENT_FUNDS
    assert "The gateway tool 'otari_code_execution' runs on this deployment's account" in response.json()["detail"]
    provider.assert_not_called()

    probe.FUNDS["available"] = Decimal("10")
    assert _tool_reasons(client, _auth(key))["otari_code_execution"] == (True, None)


def test_a_deployment_paid_model_and_its_search_are_charged_once_together(
    billed_in_loop_search: tuple[TestClient, ModuleType],
) -> None:
    client, probe = billed_in_loop_search
    _price(client, "openai:gpt-4o")
    price_fake_search(client, MASTER, per_million=1000.0)
    key = _key(client)

    response, provider = _chat_with_search(client, key, "openai:gpt-4o")

    assert response.status_code == status.HTTP_200_OK, response.text
    assert {call.kwargs["api_key"] for call in provider.call_args_list} == {"fleet-key"}
    assert [(entry[0], entry[2], entry[3]) for entry in probe.LEDGER] == [
        ("charge", 2 * COST + SEARCH_COST, "openai:gpt-4o")
    ]
    # The one charge names its search and that search's share, so the model's share is the rest.
    assert probe.TOOLS == [{"otari:web_search": ToolUse(calls=1, amount=SEARCH_COST)}]
    assert _user(client)["reserved"] == pytest.approx(0.0)


def _search(client: TestClient, key: dict[str, Any]) -> Any:
    return client.post(f"{API_ROOT}/search/fake-search", json={"query": "otari"}, headers=_auth(key))


def test_a_direct_search_on_the_deployments_account_is_gated_then_charged_what_it_cost(
    billed_search: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    client, probe = billed_search
    key = _key(client)

    response = _search(client, key)

    assert response.status_code == status.HTTP_200_OK, response.text
    # What the organization was charged is what the answer says the call cost.
    assert (response.headers[COST_USD_HEADER], response.headers[PRICING_SOURCE_HEADER]) == ("0.007000", "reported")
    assert [gate for gate, _ in probe.GATES] == ["apply_due_credit", "require_funds_on_deposit"]
    assert [(entry[0], entry[2], entry[3]) for entry in probe.LEDGER] == [
        ("charge", Decimal("0.007"), "fake:fake-search")
    ]
    # A search is no model's call, so nothing funded per model may pay for it.
    assert probe.BILLED == [("gate", None), ("charge", None)]
    assert probe.TOOLS == [{"otari:web_search": ToolUse(calls=1, amount=Decimal("0.007"))}]
    user = _user(client)
    assert user["spend"] == pytest.approx(0.007)
    assert user["reserved"] == pytest.approx(0.0)
    assert _deployment_paid_flags(db_session_factory) == [True]


def test_a_direct_search_on_the_deployments_account_is_refused_without_funds(
    billed_search: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    client, probe = billed_search
    key = _key(client)
    probe.FUNDS["available"] = Decimal("0")

    with patch("gateway.services.tools._direct_tool_call.run_direct_search", new=AsyncMock()) as searched:
        response = _search(client, key)

    assert response.status_code == status.HTTP_402_PAYMENT_REQUIRED, response.text
    assert response.headers[ERROR_CODE_HEADER] == INSUFFICIENT_FUNDS
    assert COST_USD_HEADER not in response.headers
    assert response.json()["detail"] == (
        "Insufficient funds ($0.00) to serve this request. The gateway tool 'fake-search' runs on this "
        "deployment's account, which this organization's funds pay for. Add funds to run it."
    )
    searched.assert_not_called()
    assert probe.LEDGER == []
    assert _user(client)["reserved"] == pytest.approx(0.0)
    rows = client.get(f"{API_ROOT}/usage", params={"user_id": "billed"}, headers=MASTER).json()
    assert [(row["status"], row["status_code"], row["model"]) for row in rows] == [("error", 402, "fake-search")]
    # Nothing was admitted, so nothing was paid for.
    assert _deployment_paid_flags(db_session_factory) == [False]


def test_a_direct_search_whose_funds_check_fails_is_refused_and_refunded(
    billed_search: tuple[TestClient, ModuleType], gateway_logs: pytest.LogCaptureFixture
) -> None:
    """A billing port that raises is not a refusal for want of funds: the search answers 503 and holds nothing."""
    client, probe = billed_search
    key = _key(client)
    probe.FAULTS.add("funds")

    with patch("gateway.services.tools._direct_tool_call.run_direct_search", new=AsyncMock()) as searched:
        response = _search(client, key)

    assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE, response.text
    assert response.json()["detail"] == "This organization's funds could not be checked. Retry later."
    searched.assert_not_called()
    assert probe.LEDGER == []
    assert _user(client)["reserved"] == pytest.approx(0.0)
    rows = client.get(f"{API_ROOT}/usage", params={"user_id": "billed"}, headers=MASTER).json()
    assert [(row["status"], row["status_code"], row["model"]) for row in rows] == [("error", 503, "fake-search")]
    errors = [r.getMessage() for r in gateway_logs.records if r.levelno == logging.ERROR]
    assert any("deployment-paid search" in message and "RuntimeError" in message for message in errors), errors


def _tavily_answers(client: TestClient) -> None:
    async def web_provider_client() -> AsyncIterator[httpx.AsyncClient]:
        answer = {"results": [{"url": "https://otari.example", "title": "Otari", "content": "A snippet."}]}
        transport = httpx.MockTransport(lambda _: httpx.Response(200, json=answer))
        async with httpx.AsyncClient(transport=transport) as answering:
            yield answering

    client.app.dependency_overrides[get_web_provider_client] = web_provider_client  # type: ignore[attr-defined]


def test_a_direct_search_on_the_legacy_settings_is_charged_at_the_web_search_rate(
    billed_legacy_search: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    client, probe = billed_legacy_search
    _price(client, "otari:web_search")
    key = _key(client)
    _tavily_answers(client)

    response = client.post(f"{API_ROOT}/search", json={"query": "otari"}, headers=_auth(key))

    assert response.status_code == status.HTTP_200_OK, response.text
    assert (response.headers[COST_USD_HEADER], response.headers[PRICING_SOURCE_HEADER]) == ("0.001000", "deployment")
    assert [gate for gate, _ in probe.GATES] == ["apply_due_credit", "require_funds_on_deposit"]
    assert [(entry[0], entry[2], entry[3]) for entry in probe.LEDGER] == [("charge", Decimal("0.001"), "tavily:tavily")]
    assert probe.TOOLS == [{"otari:web_search": ToolUse(calls=1, amount=Decimal("0.001"))}]
    assert _user(client)["spend"] == pytest.approx(0.001)
    assert _deployment_paid_flags(db_session_factory) == [True]


def test_a_direct_search_on_the_legacy_settings_is_refused_without_funds(
    billed_legacy_search: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    client, probe = billed_legacy_search
    _price(client, "otari:web_search")
    key = _key(client)
    probe.FUNDS["available"] = Decimal("0")

    with patch("gateway.services.tools._direct_tool_call.run_direct_search", new=AsyncMock()) as searched:
        response = client.post(f"{API_ROOT}/search/tavily", json={"query": "otari"}, headers=_auth(key))

    assert response.status_code == status.HTTP_402_PAYMENT_REQUIRED, response.text
    assert response.headers[ERROR_CODE_HEADER] == INSUFFICIENT_FUNDS
    searched.assert_not_called()
    assert probe.LEDGER == []
    assert _user(client)["reserved"] == pytest.approx(0.0)
    assert _deployment_paid_flags(db_session_factory) == [False]


def test_a_tool_admission_that_does_not_commit_is_not_served(
    billed_in_loop_search: tuple[TestClient, ModuleType],
) -> None:
    client, probe = billed_in_loop_search
    _price(client, "anthropic:claude-opus-4")
    price_fake_search(client, MASTER, per_million=1000.0)
    key = _key(client)

    with patch("gateway.api.routes._pipeline.release_session", new=AsyncMock(return_value=False)):
        response, provider = _chat_with_search(client, key, "anthropic:claude-opus-4")

    assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE, response.text
    provider.assert_not_called()
    assert probe.LEDGER == []
    assert _user(client)["reserved"] == pytest.approx(0.0)


def test_a_direct_search_whose_admission_does_not_commit_is_not_served(
    billed_search: tuple[TestClient, ModuleType],
) -> None:
    client, probe = billed_search
    key = _key(client)

    with (
        patch("gateway.api.deps.tools.release_session", new=AsyncMock(return_value=False)),
        patch("gateway.services.tools._direct_tool_call.run_direct_search", new=AsyncMock()) as searched,
    ):
        response = _search(client, key)

    assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE, response.text
    assert response.json()["detail"] == "This organization's funds could not be checked. Retry later."
    searched.assert_not_called()
    assert probe.LEDGER == []
    assert _user(client)["reserved"] == pytest.approx(0.0)


DECISION = {
    "model": "typesafe:jev-latest",
    "state": "I have been trying to connect Stripe for 3 days.",
    "questions": {"urgency": {"type": "noul", "instructions": "Does this message express urgency?"}},
}
DECISION_ANSWER = {
    "model": "jev-1.13.0",
    "answers": {"urgency": {"type": "noul", "noul": 0.97}},
    "usage": {"input_tokens": 1000, "output_tokens": 10},
}


def _price_decisions(client: TestClient) -> None:
    response = client.post(
        f"{API_ROOT}/pricing",
        json={"model_key": "typesafe:jev-latest", "input_price_per_million": 2.0, "output_price_per_million": 10.0},
        headers=MASTER,
    )
    assert response.status_code == status.HTTP_200_OK, response.text


def _decide(client: TestClient, key: dict[str, Any], **mock: Any) -> tuple[Any, AsyncMock]:
    upstream = AsyncMock(**({"return_value": DECISION_ANSWER} | mock))
    with patch("gateway.api.routes._passthrough.request_decision", upstream):
        return client.post(f"{API_ROOT}/decisions", json=DECISION, headers=_auth(key)), upstream


def test_a_decision_on_the_deployments_key_holds_its_estimate_then_is_charged_what_it_cost(
    billed_decisions: tuple[TestClient, ModuleType],
) -> None:
    client, probe = billed_decisions
    _price_decisions(client)
    key = _key(client)

    response, _ = _decide(client, key)

    assert response.status_code == status.HTTP_200_OK, response.text
    assert [gate for gate, _ in probe.GATES] == ["apply_due_credit", "require_funds_on_deposit"]
    assert [entry[0] for entry in probe.HOLDS] == ["hold", "release"]
    assert probe.HELD["amount"] == 0
    # 1000 input tokens at $2/M and 10 output tokens at $10/M, not capped by the estimate held.
    assert [(entry[0], entry[2], entry[3]) for entry in probe.LEDGER] == [
        ("charge", Decimal("0.0021"), "typesafe:jev-latest")
    ]


def test_a_decision_is_refused_without_funds_before_the_provider_is_called(
    billed_decisions: tuple[TestClient, ModuleType],
) -> None:
    client, probe = billed_decisions
    _price_decisions(client)
    key = _key(client)
    probe.FUNDS["available"] = Decimal("0")

    response, upstream = _decide(client, key)

    assert response.status_code == status.HTTP_402_PAYMENT_REQUIRED, response.text
    assert response.headers[ERROR_CODE_HEADER] == INSUFFICIENT_FUNDS
    upstream.assert_not_called()
    assert probe.LEDGER == []
    assert _user(client)["reserved"] == pytest.approx(0.0)


@pytest.mark.parametrize("priced", [True, False], ids=["hold refused", "funds gate refused"])
def test_a_decision_refused_without_funds_records_why_on_its_row(
    billed_decisions: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session], priced: bool
) -> None:
    """The setup guide reads a row by its code: without one, an unfunded decision looks like an unpriced model."""
    client, probe = billed_decisions
    if priced:
        _price_decisions(client)
    key = _key(client)
    probe.FUNDS["available"] = Decimal("0")
    probe.FUNDS["reason"] = "plan_stopped"

    response, upstream = _decide(client, key)

    assert response.status_code == status.HTTP_402_PAYMENT_REQUIRED, response.text
    upstream.assert_not_called()
    with db_session_factory() as db:
        rows = list(
            db.execute(
                select(UsageLog.status_code, UsageLog.error_code, UsageLog.error_reason).where(
                    UsageLog.user_id == "billed"
                )
            )
        )
    assert [tuple(row) for row in rows] == [(402, INSUFFICIENT_FUNDS, "plan_stopped")]
    assert response.headers["Otari-Error-Reason"] == "plan_stopped"


def test_a_decision_whose_hold_does_not_commit_is_not_served(billed_decisions: tuple[TestClient, ModuleType]) -> None:
    client, probe = billed_decisions
    _price_decisions(client)
    key = _key(client)

    with patch("gateway.api.routes._passthrough.release_session", new=_commit_fails):
        response, upstream = _decide(client, key)

    assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE, response.text
    upstream.assert_not_called()
    # The hold is ended by its name in case the commit landed; this one did not, so the release lands nothing.
    assert probe.HOLDS[1:] == [("release", probe.HOLDS[0][1], "nothing held")]
    assert probe.HELD["amount"] == 0
    assert probe.LEDGER == []
    assert _user(client)["reserved"] == pytest.approx(0.0)


def test_a_decision_on_the_deployments_key_is_charged_at_the_deployments_rate(
    billed_decisions: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    """An organization's own rate for the model does not lower what the deployment's key charges it."""
    client, probe = billed_decisions
    _price_decisions(client)
    key = _key(client)
    with db_session_factory() as db:
        organizations = [organization.id for organization in db.scalars(select(Organization))]
        assert organizations
        for organization_id in organizations:
            db.add(
                OrganizationModelPricing(
                    organization_id=organization_id,
                    model_key="typesafe:jev-latest",
                    input_price_per_million=to_usd(0.0),
                    output_price_per_million=to_usd(0.0),
                    effective_from=datetime.now(UTC) - timedelta(days=1),
                    origin=API_ORIGIN,
                )
            )
        db.commit()

    response, _ = _decide(client, key)

    assert response.status_code == status.HTTP_200_OK, response.text
    assert [(entry[0], entry[2]) for entry in probe.LEDGER] == [("charge", Decimal("0.0021"))]


def test_a_decision_whose_hold_commit_landed_unacknowledged_is_released(
    billed_decisions: tuple[TestClient, ModuleType],
) -> None:
    client, probe = billed_decisions
    _price_decisions(client)
    key = _key(client)

    with patch("gateway.api.routes._passthrough.release_session", new=_commit_lands_then_fails):
        response, upstream = _decide(client, key)

    assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE, response.text
    upstream.assert_not_called()
    assert probe.HOLDS[1:] == [("release", probe.HOLDS[0][1])]
    assert probe.HELD["amount"] == 0
    assert _user(client)["reserved"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    "available", [Decimal("0"), Decimal("0.000000001")], ids=["funds gate refused", "hold refused"]
)
def test_a_decision_refused_for_funds_keeps_the_credit_granted_just_before(
    billed_decisions: tuple[TestClient, ModuleType], available: Decimal
) -> None:
    client, probe = billed_decisions
    _price_decisions(client)
    key = _key(client)
    probe.FUNDS["available"] = available

    async def grant(billing: Any, *, organization_id: Any) -> None:
        probe.PENDING.setdefault(id(billing.session), []).append(("credit", organization_id))

    with patch.object(probe.ProbeBilling, "apply_due_credit", grant):
        response, _ = _decide(client, key)

    assert response.status_code == status.HTTP_402_PAYMENT_REQUIRED, response.text
    assert [entry[0] for entry in probe.LEDGER] == ["credit"]
    assert _user(client)["reserved"] == pytest.approx(0.0)


@pytest.mark.parametrize("ended_by", ["the provider", "the hold's commit"])
def test_a_decision_keeps_its_own_error_when_its_hold_cannot_be_released(
    billed_decisions: tuple[TestClient, ModuleType], ended_by: str
) -> None:
    client, probe = billed_decisions
    _price_decisions(client)
    key = _key(client)
    failure = DecisionProviderError("typesafe failed", status_code=429) if ended_by == "the provider" else None
    commit = patch(
        "gateway.api.routes._passthrough.release_session",
        new=_commit_lands_then_fails if ended_by == "the hold's commit" else release_session,
    )

    with commit, patch.object(probe.ProbeBilling, "release_hold", AsyncMock(side_effect=RuntimeError("billing down"))):
        response, _ = _decide(client, key, side_effect=failure)

    assert response.status_code == (429 if failure else status.HTTP_503_SERVICE_UNAVAILABLE), response.text
    assert _user(client)["reserved"] == pytest.approx(0.0)


def test_a_failed_decision_gives_its_hold_back_uncharged(billed_decisions: tuple[TestClient, ModuleType]) -> None:
    client, probe = billed_decisions
    _price_decisions(client)
    key = _key(client)

    response, _ = _decide(client, key, side_effect=DecisionProviderError("typesafe failed", status_code=503))

    assert response.status_code >= status.HTTP_500_INTERNAL_SERVER_ERROR, response.text
    assert [entry[0] for entry in probe.HOLDS] == ["hold", "release"]
    assert probe.HELD["amount"] == 0
    assert probe.LEDGER == []


def _switched_off(client: TestClient, workspace_id: str) -> None:
    response = client.put(
        f"{API_ROOT}/workspaces/{workspace_id}/hosted-providers/openai",
        json={"enabled": False},
        headers=MASTER,
    )
    assert response.status_code == status.HTTP_200_OK, response.text


def _workspace_key(client: TestClient) -> tuple[dict[str, Any], str]:
    key = _key(client)
    workspaces = client.get(f"{API_ROOT}/workspaces", headers=MASTER)
    assert workspaces.status_code == status.HTTP_200_OK, workspaces.text
    [workspace] = workspaces.json()["data"]
    return key, workspace["id"]


def test_a_batch_accepted_before_its_workspace_switched_the_provider_off_is_still_read_and_charged(
    billed: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    client, probe = billed
    _price(client, "openai:gpt-4o")
    key, workspace_id = _workspace_key(client)

    created, _ = _create_batch(client, key, "batch_accepted")
    assert created.status_code == status.HTTP_200_OK, created.text
    with db_session_factory() as db:
        recorded = db.execute(select(BatchRecord.workspace_id).where(BatchRecord.id == "batch_accepted"))
        assert recorded.scalar_one() == uuid.UUID(workspace_id)

    _switched_off(client, workspace_id)
    with (
        patch("gateway.api.routes.batches.AnyLLM.get_provider_class", return_value=_SupportsBatch),
        patch("gateway.api.routes.batches.aretrieve_batch", new=AsyncMock(return_value=_batch("batch_accepted"))),
    ):
        retrieved = client.get(f"{API_ROOT}/batches/batch_accepted?provider=openai", headers=_auth(key))

    assert retrieved.status_code == status.HTTP_200_OK, retrieved.text

    with (
        patch(
            "gateway.api.routes.batches.aretrieve_batch",
            new=AsyncMock(return_value=_batch("batch_accepted", "completed")),
        ),
        patch("gateway.api.routes.batches.aretrieve_batch_results", new=AsyncMock(return_value=_batch_results())),
    ):
        read = client.get(f"{API_ROOT}/batches/batch_accepted/results?provider=openai", headers=_auth(key))

    assert read.status_code == status.HTTP_200_OK, read.text
    assert _charges(probe)[-1] == COST
    assert probe.HELD["amount"] == 0

    refused, create = _create_batch(client, key, "batch_after_the_switch")
    assert refused.status_code == status.HTTP_403_FORBIDDEN, refused.text
    assert refused.headers[ERROR_CODE_HEADER] == MODEL_NOT_ALLOWED
    create.assert_not_called()


def test_a_deployment_paid_video_accepted_before_its_workspace_switched_the_provider_off_is_still_read_and_charged(
    billed: tuple[TestClient, ModuleType],
) -> None:
    client, probe = billed
    _price_video(client)
    key, workspace_id = _workspace_key(client)

    started, _ = _start_video(client, key, "video_accepted")
    assert started.status_code == status.HTTP_200_OK, started.text
    assert probe.HELD["amount"] == VIDEO_ESTIMATE

    _switched_off(client, workspace_id)
    with patch("gateway.api.routes.videos.aretrieve_video", new=AsyncMock(return_value=_video("video_accepted"))):
        retrieved = client.get(f"{API_ROOT}/videos/video_accepted", headers=_auth(key))

    assert retrieved.status_code == status.HTTP_200_OK, retrieved.text

    with patch(
        "gateway.api.routes.videos.aretrieve_video",
        new=AsyncMock(return_value=_video("video_accepted", "completed", seconds=8)),
    ):
        read = client.get(f"{API_ROOT}/videos/video_accepted", headers=_auth(key))

    assert read.status_code == status.HTTP_200_OK, read.text
    assert _charges(probe)[-1] == VIDEO_ESTIMATE
    assert probe.HELD["amount"] == 0

    refused, start = _start_video(client, key, "video_after_the_switch")
    assert refused.status_code == status.HTTP_403_FORBIDDEN, refused.text
    assert refused.headers[ERROR_CODE_HEADER] == MODEL_NOT_ALLOWED
    start.assert_not_called()


def _accepted_batch_then_switched_off(client: TestClient, batch_id: str) -> dict[str, Any]:
    _price(client, "openai:gpt-4o")
    key, workspace_id = _workspace_key(client)
    created, _ = _create_batch(client, key, batch_id)
    assert created.status_code == status.HTTP_200_OK, created.text
    _switched_off(client, workspace_id)
    return key


def test_the_sweep_charges_a_batch_accepted_before_its_workspace_switched_the_provider_off(
    billed: tuple[TestClient, ModuleType],
) -> None:
    client, probe = billed
    _accepted_batch_then_switched_off(client, "batch_swept")

    with (
        patch(f"{BATCHES}.aretrieve_batch", new=AsyncMock(return_value=_batch("batch_swept", "completed"))),
        patch(f"{BATCHES}.aretrieve_batch_results", new=AsyncMock(return_value=_batch_results())),
    ):
        settled = _sweep_batches(client)

    assert settled == 1
    assert _charges(probe) == [COST]
    assert _held(probe) == 0


def test_the_sweep_charges_a_video_accepted_before_its_workspace_switched_the_provider_off(
    billed: tuple[TestClient, ModuleType],
) -> None:
    client, probe = billed
    _price_video(client)
    key, workspace_id = _workspace_key(client)
    started, _ = _start_video(client, key, "video_swept")
    assert started.status_code == status.HTTP_200_OK, started.text
    _switched_off(client, workspace_id)
    finished = _video_answers(video_swept=_video("video_swept", "completed", seconds=8))

    with patch("gateway.api.routes._video_settlement.aretrieve_video", new=finished):
        settled = _sweep_videos(client)

    assert settled == 1
    assert _charges(probe) == [VIDEO_ESTIMATE]
    assert probe.HELD["amount"] == 0


def test_a_batch_accepted_before_its_workspace_switched_the_provider_off_can_still_be_canceled(
    billed: tuple[TestClient, ModuleType],
) -> None:
    client, _ = billed
    key = _accepted_batch_then_switched_off(client, "batch_to_cancel")
    running = AsyncMock(return_value=_batch("batch_to_cancel", "in_progress"))
    cancel = AsyncMock(return_value=_batch("batch_to_cancel", "cancelled"))

    with (
        patch("gateway.api.routes.batches.aretrieve_batch", new=running),
        patch("gateway.api.routes.batches.acancel_batch", new=cancel),
    ):
        response = client.post(f"{API_ROOT}/batches/batch_to_cancel/cancel?provider=openai", headers=_auth(key))

    assert response.status_code == status.HTTP_200_OK, response.text
    cancel.assert_awaited_once()


def test_a_batch_accepted_before_its_workspace_switched_the_provider_off_is_still_listed(
    billed: tuple[TestClient, ModuleType],
) -> None:
    client, _ = billed
    key = _accepted_batch_then_switched_off(client, "batch_listed")

    with patch("gateway.api.routes.batches.alist_batches", new=AsyncMock(return_value=[_batch("batch_listed")])):
        response = client.get(f"{API_ROOT}/batches?provider=openai", headers=_auth(key))

    assert response.status_code == status.HTTP_200_OK, response.text
    assert [batch["id"] for batch in response.json()["data"]] == ["batch_listed"]
