"""The direct tool service on its own: the order of its steps, its refusals, and what it holds, refunds and settles.

A search runs on any-search's ``fake`` provider and a fetch on any-fetch's; who pays, the ledger, the gates
and the workspace's policy are fakes that record what the service asked of them.
"""

import asyncio
import ipaddress
import logging
import uuid
from collections.abc import Awaitable, Callable, Coroutine, Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

import anyio
import httpx
import pytest

from gateway.core.config import COST_USD_HEADER, PRICING_SOURCE_HEADER, GatewayConfig
from gateway.core.error_codes import ERROR_CODE_HEADER, PRICING_REQUIRED
from gateway.exceptions.tools_exceptions import (
    DirectToolCallError,
    FundsCheckFailedError,
    WebSearchPolicyResolutionFailedError,
    WebSearchPolicyResolutionFailure,
)
from gateway.models.tools import ResolvedWebSearchConfig
from gateway.ports.billing_port import FUNDS_CHECK_UNAVAILABLE_DETAIL, ToolUse
from gateway.schemas.tools import FetchRequest, SearchRequest, SearchResponse
from gateway.services.tools import (
    DirectCaller,
    DirectToolCall,
    DirectToolRate,
    DirectToolResult,
    DirectToolService,
    DirectToolUsage,
)
from gateway.services.upstream_redaction import PASSTHROUGH_PROVIDER_ERROR_DETAIL
from gateway.services.web_retrieval_network import SystemAddressResolver

WORKSPACE = uuid.uuid4()
RATE_LIMIT = {"X-RateLimit-Limit": "3"}


class _Accounts:
    def __init__(self, *, refusal: str | None = None) -> None:
        self.refusal = refusal
        self.kinds: list[str] = []

    def names_end_user(self, caller: DirectCaller) -> bool:
        return False

    def billed_user(self, caller: DirectCaller) -> str:
        return "billed"

    async def end_user(self, api_key: Any, external_id: str, *, requested_budget_id: str | None) -> tuple[str, None]:
        raise AssertionError("no end user is named")

    async def tool_refusal(self, api_key: Any, *, kind: str, provider: str, tool: str) -> str | None:
        self.kinds.append(kind)
        return self.refusal


class _Ledger:
    def __init__(
        self, *, rate: Decimal | None = Decimal("0.01"), funding: Exception | None = None, admits: bool = True
    ) -> None:
        self.rate = rate
        self.funding = funding
        # False is a call with no organization to charge, which is admitted with nothing to settle.
        self.admits = admits
        self.committed = True
        self.steps: list[Any] = []

    async def workspace_of(self, api_key_id: str | None) -> uuid.UUID:
        return WORKSPACE

    async def organization_of(self, api_key_id: str | None) -> None:
        return None

    async def unit_rate(self, call: DirectToolCall[Any], *, organization_id: uuid.UUID | None) -> DirectToolRate | None:
        return DirectToolRate(self.rate, "deployment") if self.rate is not None else None

    async def hold(self, user_id: str, amount: Decimal, **_: Any) -> str:
        self.steps.append(("hold", user_id, amount))
        return "hold"

    async def refund(self, hold: object) -> None:
        self.steps.append(("refund", hold))

    async def settle(self, hold: object, cost: Decimal) -> None:
        self.steps.append(("settle", hold, cost))

    async def admit_funding(self, **_: Any) -> str | None:
        if self.funding is not None:
            raise self.funding
        self.steps.append(("admit_funding",))
        return "funding" if self.admits else None

    async def settle_funding(
        self, funding: object, cost: Decimal, *, tools: Mapping[str, ToolUse], model: str, description: str
    ) -> None:
        self.steps.append(("settle_funding", funding, cost, description, dict(tools)))

    async def release(self) -> bool:
        self.steps.append(("release",))
        return self.committed


class _Gates:
    def __init__(self, *, failing_writer: Exception | None = None) -> None:
        self.failing_writer = failing_writer
        self.rows: list[DirectToolUsage] = []
        self.tracked: list[str] = []

    async def check_rate_limit(self, user_id: str) -> dict[str, str]:
        return dict(RATE_LIMIT)

    async def admit_rules(self, **_: Any) -> None:
        return None

    def track(self, *, model: str, **_: Any) -> None:
        self.tracked.append(model)

    async def record(self, usage: DirectToolUsage) -> None:
        if self.failing_writer is not None:
            raise self.failing_writer
        self.rows.append(usage)


class _Policies:
    def __init__(self, answer: ResolvedWebSearchConfig | None = None, *, unreadable: bool = False) -> None:
        self.answer = answer
        self.unreadable = unreadable

    async def resolve(self, workspace_id: uuid.UUID, requested_tools: Any) -> ResolvedWebSearchConfig | None:
        if self.unreadable:
            raise WebSearchPolicyResolutionFailedError(WebSearchPolicyResolutionFailure.STORED_POLICY_INVALID)
        return self.answer


def _config(**updates: Any) -> GatewayConfig:
    options = {"hits": [{"url": "https://example.com/otari"}], "cost": 0.007}
    page = {"text": "The canned page.", "cost": 0.002}
    return GatewayConfig(
        require_pricing=updates.pop("require_pricing", False),
        web_fetch_enabled=updates.pop("web_fetch_enabled", True),
        search_tools={"fake-search": {"provider": "fake", "options": options}, "fake-free": {"provider": "fake"}},
        fetch_tools={"fake-fetch": {"provider": "fake", "options": page}},
        **updates,
    )


async def _search(
    *,
    tool: str | None = "fake-search",
    accounts: _Accounts | None = None,
    ledger: _Ledger | None = None,
    gates: _Gates | None = None,
    policies: _Policies | None = None,
    request: dict[str, Any] | None = None,
    run: Callable[[], Awaitable[DirectToolResult[Any]]] | None = None,
    **config: Any,
) -> Any:
    """Run one billed search; ``run`` stands in for the provider call, which answers from the config by default."""
    async with httpx.AsyncClient() as client:
        service = DirectToolService(
            config=_config(**config),
            accounts=accounts or _Accounts(),
            ledger=ledger or _Ledger(),
            gates=gates or _Gates(),
            policies=policies or _Policies(),
            web_client=client,
        )
        caller = DirectCaller(api_key=None, is_master_key=True, user="billed", end_user_budget_id=None, request_id="r1")
        if run is None:
            return await service.search(
                SearchRequest(query="otari", **(request or {})), caller=caller, tool_name=tool, endpoint="/v1/search"
            )
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr("gateway.services.tools._direct_tool_call.run_direct_search", lambda *_: run())
            return await service.search(
                SearchRequest(query="otari"), caller=caller, tool_name=tool, endpoint="/v1/search"
            )


@dataclass(frozen=True)
class _Result:
    """What a search's provider answered, and what it said the call cost."""

    response: SearchResponse
    cost: Decimal | None


# Any answer will do: these tests are about the settlement after it.
_RESPONSE = SearchResponse(search_tool="fake-search", results=[])


# What one served deployment-paid search owes the organization: one call at its settled cost.
_TOOLS_OWED = {"otari:web_search": ToolUse(calls=1, amount=Decimal("0.007"))}


def _assert_billed_once(ledger: _Ledger, gates: _Gates) -> None:
    """The disconnect charged everything exactly once, and refunded nothing."""
    assert [step for step in ledger.steps if step[0] in ("settle", "settle_funding", "refund")] == [
        ("settle_funding", "funding", Decimal("0.007"), "fake:fake-search", _TOOLS_OWED),
        ("settle", "hold", Decimal("0.007")),
    ]
    assert [row.status for row in gates.rows] == ["success"]


@dataclass
class _StepHeld:
    """A settlement step held mid-write, as one whose database write hangs when the client hangs up."""

    held: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)


def _drops_at(
    dropped_at: str, step: str, held: _StepHeld, settling: Callable[..., Awaitable[None]], *args: Any
) -> Callable[..., Awaitable[None]]:
    """``settling`` at ``step``, held mid-write until the client that hung up has left, then run to the end.

    As a shield does, the held step swallows the disconnect and raises it again once its write has landed, so
    the cancellation reaches the service through this step, as a real one does when the connection drops.
    """

    async def wedged(*settling_args: Any, **settling_kwargs: Any) -> None:
        if step != dropped_at:
            await settling(*args, *settling_args, **settling_kwargs)
            return
        held.held.set()
        dropped = False
        while True:
            try:
                await asyncio.shield(held.release.wait())
                break
            except asyncio.CancelledError:
                dropped = True
        await settling(*args, *settling_args, **settling_kwargs)
        if dropped:
            raise asyncio.CancelledError

    return wedged


async def _dropped_by_its_client(call: Coroutine[Any, Any, Any], step: _StepHeld) -> BaseException:
    """Run ``call`` in a task, cancel it from the outside while a settlement step is held, then let the step finish.

    Returns the failure the task ended with, which is the disconnect its caller gets.
    """
    task = asyncio.create_task(call)
    await step.held.wait()
    task.cancel()
    step.release.set()
    with pytest.raises(BaseException) as caught:
        await task
    return caught.value


@pytest.mark.asyncio
async def test_a_served_call_settles_its_hold_at_the_reported_cost() -> None:
    ledger, gates = _Ledger(), _Gates()

    outcome = await _search(ledger=ledger, gates=gates)

    assert outcome.response.search_tool == "fake-search"
    assert outcome.headers == {**RATE_LIMIT, COST_USD_HEADER: "0.007000", PRICING_SOURCE_HEADER: "reported"}
    assert ledger.steps == [
        ("hold", "billed", Decimal("0.01")),
        ("admit_funding",),
        ("release",),
        (
            "settle_funding",
            "funding",
            Decimal("0.007"),
            "fake:fake-search",
            {"otari:web_search": ToolUse(calls=1, amount=Decimal("0.007"))},
        ),
        ("settle", "hold", Decimal("0.007")),
    ]
    assert gates.tracked == ["fake-search"]
    (row,) = gates.rows
    assert (row.status, row.cost, row.total_tokens, row.request_group_id) == ("success", Decimal("0.007"), 0, "r1")
    assert (row.workspace_id, row.model, row.provider, row.endpoint) == (WORKSPACE, "fake-search", "fake", "/v1/search")
    assert row.deployment_paid is True


@pytest.mark.asyncio
async def test_a_call_admitted_with_nothing_to_charge_is_not_marked_deployment_paid() -> None:
    ledger, gates = _Ledger(admits=False), _Gates()

    await _search(ledger=ledger, gates=gates)

    assert ("settle_funding",) not in [step[:1] for step in ledger.steps]
    (row,) = gates.rows
    assert (row.status, row.deployment_paid) == ("success", False)


@pytest.mark.asyncio
async def test_a_call_whose_provider_reports_no_cost_settles_at_the_rate() -> None:
    ledger = _Ledger()

    outcome = await _search(tool="fake-free", ledger=ledger)

    assert ledger.steps[-1] == ("settle", "hold", Decimal("0.01"))
    assert outcome.headers[COST_USD_HEADER] == "0.010000"
    assert outcome.headers[PRICING_SOURCE_HEADER] == "deployment"


@pytest.mark.asyncio
async def test_an_unpriced_call_answers_without_a_cost() -> None:
    ledger = _Ledger(rate=None)

    outcome = await _search(tool="fake-free", ledger=ledger)

    assert ledger.steps[-1] == ("settle", "hold", Decimal(0))
    assert outcome.headers == RATE_LIMIT


@pytest.mark.asyncio
async def test_an_unknown_tool_is_refused_before_anything_is_held_and_logged_under_its_name() -> None:
    ledger, gates = _Ledger(), _Gates()

    with pytest.raises(DirectToolCallError) as refused:
        await _search(tool="nope", ledger=ledger, gates=gates)

    assert refused.value.status_code == 400
    assert ledger.steps == []
    (row,) = gates.rows
    assert (row.model, row.provider, row.status_code, row.counts_toward_budget) == ("nope", None, 400, True)


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [RuntimeError("the writer is gone"), TimeoutError()], ids=["writer", "database"])
async def test_a_refusal_whose_row_cannot_be_written_answers_all_the_same(error: Exception) -> None:
    with pytest.raises(DirectToolCallError) as refused:
        await _search(tool="nope", gates=_Gates(failing_writer=error))

    assert refused.value.status_code == 400


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("policies", "status"),
    [
        pytest.param(_Policies(unreadable=True), 503, id="unreadable"),
        pytest.param(
            _Policies(
                ResolvedWebSearchConfig(
                    enabled=False,
                    max_results=None,
                    purpose_hint=None,
                    allowed_domains=None,
                    blocked_domains=None,
                    provider_options=None,
                    authorized_tools=None,
                )
            ),
            403,
            id="switched-off",
        ),
    ],
)
async def test_the_workspaces_policy_refuses_before_the_hold(policies: _Policies, status: int) -> None:
    ledger = _Ledger()

    with pytest.raises(DirectToolCallError) as refused:
        await _search(ledger=ledger, policies=policies)

    assert refused.value.status_code == status
    assert ledger.steps == []


@pytest.mark.asyncio
async def test_a_key_without_the_tool_is_refused_before_the_hold() -> None:
    ledger = _Ledger()

    with pytest.raises(DirectToolCallError) as refused:
        await _search(ledger=ledger, accounts=_Accounts(refusal="Search tool 'fake-search' is not permitted."))

    assert (refused.value.status_code, refused.value.message) == (403, "Search tool 'fake-search' is not permitted.")
    assert ledger.steps == []


@pytest.mark.asyncio
async def test_an_unpriced_call_under_require_pricing_is_refused_after_the_hold_and_refunded() -> None:
    ledger, gates = _Ledger(rate=None), _Gates()

    with pytest.raises(DirectToolCallError) as refused:
        await _search(ledger=ledger, gates=gates, require_pricing=True)

    assert refused.value.status_code == 402
    assert refused.value.headers is not None and refused.value.headers[ERROR_CODE_HEADER] == PRICING_REQUIRED
    assert ledger.steps == [("hold", "billed", Decimal(0)), ("refund", "hold")]
    assert [row.status_code for row in gates.rows] == [402]


@pytest.mark.asyncio
async def test_a_funds_check_that_fails_is_a_503_after_a_refund() -> None:
    ledger = _Ledger(funding=FundsCheckFailedError("RuntimeError"))

    with pytest.raises(DirectToolCallError) as refused:
        await _search(ledger=ledger)

    assert (refused.value.status_code, refused.value.message) == (503, FUNDS_CHECK_UNAVAILABLE_DETAIL)
    assert ledger.steps[-1] == ("refund", "hold")


@pytest.mark.asyncio
async def test_a_deployment_paid_call_whose_admission_does_not_commit_is_not_served() -> None:
    ledger, gates = _Ledger(), _Gates()
    ledger.committed = False

    with pytest.raises(DirectToolCallError) as refused:
        await _search(ledger=ledger, gates=gates)

    assert refused.value.status_code == 503
    assert ledger.steps[-1] == ("refund", "hold")
    assert [row.status for row in gates.rows] == ["error"]


@pytest.mark.asyncio
async def test_a_provider_failure_is_a_502_with_its_safe_fields_and_a_refund() -> None:
    ledger, gates = _Ledger(), _Gates()
    failing = {"provider_options": {"error": "http_error", "error_status": 503}}

    with pytest.raises(DirectToolCallError) as failed:
        await _search(ledger=ledger, gates=gates, request=failing)

    assert (failed.value.status_code, failed.value.message) == (502, PASSTHROUGH_PROVIDER_ERROR_DETAIL)
    assert failed.value.headers is not None and failed.value.headers["Otari-Error-Status"] == "503"
    assert ledger.steps[-1] == ("refund", "hold")
    (row,) = gates.rows
    assert (row.status, row.status_code, row.cost, row.counts_toward_budget) == ("error", 503, None, True)
    # The provider was called on admitted funds, so the failed call is still the deployment's.
    assert row.deployment_paid is True


@pytest.mark.asyncio
async def test_a_canceled_call_is_refunded() -> None:
    ledger = _Ledger()

    async def canceled(*_: Any, **__: Any) -> Any:
        raise asyncio.CancelledError

    with (
        pytest.MonkeyPatch.context() as patch,
        pytest.raises(asyncio.CancelledError),
    ):
        patch.setattr("gateway.services.tools._direct_tool_call.run_direct_search", canceled)
        await _search(ledger=ledger)

    assert ledger.steps[-1] == ("refund", "hold")


@pytest.mark.asyncio
@pytest.mark.parametrize("dropped_at", ["usage", "funding", "hold"], ids=["usage", "funding", "hold"])
async def test_a_call_canceled_after_the_provider_answered_is_still_charged(dropped_at: str) -> None:
    """A client that leaves while a settlement step runs still leaves the call billed."""
    ledger, gates = _Ledger(), _Gates()
    step = _StepHeld()

    async def run() -> _Result:
        return _Result(_RESPONSE, Decimal("0.007"))

    async def search() -> Any:
        return await _search(ledger=ledger, gates=gates, run=run)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(gates, "record", _drops_at(dropped_at, "usage", step, _Gates.record, gates))
        patch.setattr(ledger, "settle_funding", _drops_at(dropped_at, "funding", step, _Ledger.settle_funding, ledger))
        patch.setattr(ledger, "settle", _drops_at(dropped_at, "hold", step, _Ledger.settle, ledger))
        caught = await _dropped_by_its_client(search(), step)

    assert type(caught) is asyncio.CancelledError
    _assert_billed_once(ledger, gates)


@pytest.mark.asyncio
async def test_a_call_canceled_by_an_anyio_scope_after_the_provider_answered_is_still_charged() -> None:
    """The same disconnect, raised by an anyio cancel scope as Starlette raises it on a hang-up."""
    ledger, gates = _Ledger(), _Gates()
    step = _StepHeld()
    caught: list[type[BaseException]] = []
    scope: anyio.CancelScope | None = None
    loop = asyncio.get_running_loop()

    async def run() -> _Result:
        return _Result(_RESPONSE, Decimal("0.007"))

    def hang_up() -> None:
        # From the loop's own callback queue, so the scope is cancelled while the held write is suspended
        # inside the service's shield, and the escape check that follows is the one that notices.
        assert scope is not None
        scope.cancel()
        step.release.set()

    async def search() -> None:
        nonlocal scope
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(ledger, "settle", _drops_at("hold", "hold", step, _Ledger.settle, ledger))
            with anyio.CancelScope() as scope:
                try:
                    await _search(ledger=ledger, gates=gates, run=run)
                except BaseException as exc:
                    caught.append(type(exc))
                    raise
                pytest.fail("the cancelled call answered its client")

    async def hang_up_once_held() -> None:
        await step.held.wait()
        loop.call_soon(hang_up)

    async with anyio.create_task_group() as group:
        group.start_soon(search)
        group.start_soon(hang_up_once_held)

    assert caught == [asyncio.CancelledError]
    _assert_billed_once(ledger, gates)


@pytest.mark.asyncio
async def test_a_usage_write_that_fails_still_settles_what_the_call_owes() -> None:
    """The provider was paid, so a sick writer does not leave the funding and the hold open."""
    ledger, gates = _Ledger(), _Gates(failing_writer=RuntimeError("the writer is gone"))

    with pytest.raises(RuntimeError, match="the writer is gone"):
        await _search(ledger=ledger, gates=gates)

    assert ledger.steps[-2:] == [
        ("settle_funding", "funding", Decimal("0.007"), "fake:fake-search", _TOOLS_OWED),
        ("settle", "hold", Decimal("0.007")),
    ]
    assert ("refund", "hold") not in ledger.steps, ledger.steps
    assert gates.rows == []


async def _fetch(
    url: str = "https://example.com/article",
    *,
    accounts: _Accounts | None = None,
    ledger: _Ledger | None = None,
    gates: _Gates | None = None,
    policies: _Policies | None = None,
    options: dict[str, Any] | None = None,
    tool: str = "fake-fetch",
    **config: Any,
) -> Any:
    async with httpx.AsyncClient() as client:
        service = DirectToolService(
            config=_config(**config),
            accounts=accounts or _Accounts(),
            ledger=ledger or _Ledger(),
            gates=gates or _Gates(),
            policies=policies or _Policies(),
            web_client=client,
        )
        caller = DirectCaller(api_key=None, is_master_key=True, user="billed", end_user_budget_id=None, request_id="r2")
        request = FetchRequest(url=url, provider_options=options)
        return await service.fetch(request, caller=caller, tool_name=tool, endpoint="/v1/fetch")


@pytest.mark.asyncio
async def test_a_served_fetch_settles_at_its_reported_cost_and_asks_for_the_fetch_tool() -> None:
    accounts, ledger, gates = _Accounts(), _Ledger(), _Gates()

    outcome = await _fetch(accounts=accounts, ledger=ledger, gates=gates)

    assert (outcome.response.fetch_tool, outcome.response.text) == ("fake-fetch", "The canned page.")
    assert accounts.kinds == ["fetch"]
    assert ledger.steps[-1] == ("settle", "hold", Decimal("0.002"))
    (row,) = gates.rows
    assert (row.status, row.endpoint, row.request_group_id, row.deployment_paid) == ("success", "/v1/fetch", "r2", True)


@pytest.mark.asyncio
async def test_a_fetch_admitted_with_nothing_to_charge_is_not_marked_deployment_paid() -> None:
    gates = _Gates()

    await _fetch(ledger=_Ledger(admits=False), gates=gates)

    (row,) = gates.rows
    assert (row.status, row.deployment_paid) == ("success", False)


@pytest.mark.asyncio
async def test_a_fetch_with_web_fetch_off_is_refused_before_the_hold() -> None:
    ledger = _Ledger()

    with pytest.raises(DirectToolCallError) as refused:
        await _fetch(ledger=ledger, web_fetch_enabled=False)

    assert refused.value.status_code == 400
    assert ledger.steps == []


@pytest.mark.asyncio
async def test_a_page_found_at_a_disallowed_url_is_a_refusal_after_the_hold() -> None:
    """The provider's call refuses where it found the page, so the hold is refunded and the row is a refusal."""
    ledger, gates = _Ledger(), _Gates()
    policy = ResolvedWebSearchConfig(
        enabled=True,
        max_results=None,
        purpose_hint=None,
        allowed_domains=None,
        blocked_domains=("example.org",),
        provider_options=None,
        authorized_tools=None,
    )

    with pytest.raises(DirectToolCallError) as refused:
        await _fetch(
            ledger=ledger, gates=gates, policies=_Policies(policy), options={"final_url": "https://example.org/x"}
        )

    assert refused.value.status_code == 403
    assert ledger.steps[-1] == ("refund", "hold")
    (row,) = gates.rows
    assert (row.status, row.status_code, row.cost) == ("error", 403, None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer", [(), (ipaddress.ip_address("10.0.0.7"),)], ids=["does not resolve", "resolves to a private address"]
)
async def test_a_host_the_builtin_fetcher_refuses_is_a_400_refusal_not_a_provider_failure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, answer: tuple[Any, ...]
) -> None:
    """The caller's URL is refused after the lookup: the hold is refunded, the row is a 400, nothing is logged."""

    async def resolve(self: SystemAddressResolver, host: str, port: int) -> tuple[Any, ...]:
        return answer

    monkeypatch.setattr(SystemAddressResolver, "resolve", resolve)
    ledger, gates = _Ledger(), _Gates()

    with caplog.at_level(logging.WARNING, logger="gateway"), pytest.raises(DirectToolCallError) as refused:
        await _fetch("https://nowhere.example/page", tool="builtin_fetch", ledger=ledger, gates=gates)

    assert refused.value.status_code == 400
    assert refused.value.message.startswith("The URL cannot be fetched")
    assert ledger.steps[-1] == ("refund", "hold")
    (row,) = gates.rows
    assert (row.status, row.status_code, row.cost, row.provider) == ("error", 400, None, "builtin")
    # Refused after the funds were admitted, so the row is still the deployment's.
    assert row.deployment_paid is True
    assert not [record for record in caplog.records if record.levelno >= logging.WARNING]


@pytest.mark.asyncio
async def test_a_providers_failure_is_logged_as_a_warning_not_an_error(caplog: pytest.LogCaptureFixture) -> None:
    failing = {"error": "http_error", "error_status": 503}

    with caplog.at_level(logging.WARNING, logger="gateway"), pytest.raises(DirectToolCallError) as failed:
        await _fetch(options=failing)

    assert failed.value.status_code == 502
    (record,) = [record for record in caplog.records if "failed for tool" in record.getMessage()]
    assert record.levelno == logging.WARNING


@pytest.mark.asyncio
async def test_a_failure_outside_the_provider_is_still_logged_as_an_error(caplog: pytest.LogCaptureFixture) -> None:
    async def broken(*_: Any, **__: Any) -> Any:
        raise RuntimeError("a bug of the gateway's own")

    with (
        pytest.MonkeyPatch.context() as patch,
        caplog.at_level(logging.WARNING, logger="gateway"),
        pytest.raises(DirectToolCallError) as failed,
    ):
        patch.setattr("gateway.services.tools._direct_tool_call.run_direct_fetch", broken)
        await _fetch()

    assert failed.value.status_code == 502
    (record,) = [record for record in caplog.records if "failed for tool" in record.getMessage()]
    assert (record.levelno, record.getMessage().endswith("RuntimeError")) == (logging.ERROR, True)


@pytest.mark.asyncio
async def test_an_exception_inside_the_fetcher_is_still_logged_as_an_error(caplog: pytest.LogCaptureFixture) -> None:
    """fetch_page turns it into an ``internal_error`` failure: the gateway's side, not the provider's answer."""
    with caplog.at_level(logging.WARNING, logger="gateway"), pytest.raises(DirectToolCallError) as failed:
        await _fetch(options={"leak_url": True})

    assert failed.value.status_code == 502
    assert failed.value.headers is not None and failed.value.headers["Otari-Error-Tag"] == "internal_error"
    (record,) = [record for record in caplog.records if "failed for tool" in record.getMessage()]
    assert record.levelno == logging.ERROR
