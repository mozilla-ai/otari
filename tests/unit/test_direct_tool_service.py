"""The direct tool service on its own: the order of its steps, its refusals, and what it holds, refunds and settles.

A search runs on any-search's ``fake`` provider and a fetch on any-fetch's; who pays, the ledger, the gates
and the workspace's policy are fakes that record what the service asked of them.
"""

import asyncio
import contextlib
import ipaddress
import logging
import uuid
from collections.abc import Awaitable, Callable, Coroutine, Iterator, Mapping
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
from gateway.models.tools import ResolvedWebSearchConfig, WebSearchCredential, WebToolCredentialSource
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
        self.checked: list[tuple[str, str]] = []

    def names_end_user(self, caller: DirectCaller) -> bool:
        return False

    def billed_user(self, caller: DirectCaller) -> str:
        return "billed"

    async def end_user(self, api_key: Any, external_id: str, *, requested_budget_id: str | None) -> tuple[str, None]:
        raise AssertionError("no end user is named")

    async def tool_refusal(self, api_key: Any, *, kind: str, provider: str, tool: str) -> str | None:
        self.kinds.append(kind)
        self.checked.append((provider, tool))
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
        self.held_on: list[str] = []

    async def workspace_of(self, api_key_id: str | None) -> uuid.UUID:
        return WORKSPACE

    async def organization_of(self, api_key_id: str | None) -> None:
        return None

    async def unit_rate(self, call: DirectToolCall[Any], *, organization_id: uuid.UUID | None) -> DirectToolRate | None:
        return DirectToolRate(self.rate, "deployment") if self.rate is not None else None

    async def hold(self, user_id: str, amount: Decimal, *, provider: str, **_: Any) -> str:
        self.steps.append(("hold", user_id, amount))
        self.held_on.append(provider)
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
        self.admitted: list[tuple[str, str]] = []

    async def check_rate_limit(self, user_id: str) -> dict[str, str]:
        return dict(RATE_LIMIT)

    async def admit_rules(self, *, provider: str, tool: str, **_: Any) -> None:
        self.admitted.append((provider, tool))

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
    """A settlement step held mid-write, as one whose database write is still running when the client leaves."""

    held: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)


def _holds_at(
    step_to_hold: str, step: str, held: _StepHeld, settling: Callable[..., Awaitable[None]], *args: Any
) -> Callable[..., Awaitable[None]]:
    """``settling`` at ``step``, waiting on the test's release first, so a cancellation can land on it.

    The wait is the write: whoever cancels the call cancels it there, with no shield of the fake's between them.
    """

    async def wedged(*settling_args: Any, **settling_kwargs: Any) -> None:
        if step == step_to_hold:
            held.held.set()
            await held.release.wait()
        await settling(*args, *settling_args, **settling_kwargs)

    return wedged


def _step_watchers(
    dropped_at: str, step: _StepHeld, ledger: _Ledger, gates: _Gates
) -> dict[str, Callable[[], Awaitable[None]]]:
    """The three settlement steps; only the one at ``dropped_at`` waits on the test's release."""
    return {
        "usage": _holds_at(dropped_at, "usage", step, _Gates.record, gates),
        "funding": _holds_at(dropped_at, "funding", step, _Ledger.settle_funding, ledger),
        "hold": _holds_at(dropped_at, "hold", step, _Ledger.settle, ledger),
    }


@dataclass
class _Held:
    """:meth:`patched` with a settlement step of a search's settlement held, for tests to cancel the call there."""

    dropped_at: str
    ledger: _Ledger = field(default_factory=_Ledger)
    gates: _Gates = field(default_factory=_Gates)
    step: _StepHeld = field(default_factory=_StepHeld)

    @contextlib.contextmanager
    def patched(self) -> Iterator[None]:
        watchers = _step_watchers(self.dropped_at, self.step, self.ledger, self.gates)
        with (
            pytest.MonkeyPatch.context() as patch,
            anyio.fail_after(5),  # a settlement that never finishes fails here instead of hanging the run
        ):
            patch.setattr(self.gates, "record", watchers["usage"])
            patch.setattr(self.ledger, "settle_funding", watchers["funding"])
            patch.setattr(self.ledger, "settle", watchers["hold"])
            yield

    def search(self) -> Coroutine[Any, Any, Any]:
        """The service's call, which the test cancels while one of its settlement steps is held."""

        async def run() -> _Result:
            return _Result(_RESPONSE, Decimal("0.007"))

        return _search(ledger=self.ledger, gates=self.gates, run=run)


async def _dropped_by_its_client(call: Coroutine[Any, Any, Any], step: _StepHeld) -> BaseException:
    """Run ``call`` in a task, cancel it from the outside while a settlement step is held, then let the step finish.

    Returns the failure the task ended with, which is the disconnect its caller gets.
    """
    task = asyncio.create_task(call)
    await asyncio.wait_for(step.held.wait(), 5)
    task.cancel()
    step.release.set()
    with anyio.fail_after(5), pytest.raises(BaseException) as caught:
        await task
    return caught.value


async def _canceled_twice_by_its_client(call: Coroutine[Any, Any, Any], step: _StepHeld) -> BaseException:
    """Run ``call`` in a task and cancel it twice, the second once the first has landed, then let the step finish."""
    task = asyncio.create_task(call)
    await asyncio.wait_for(step.held.wait(), 5)
    task.cancel()
    await asyncio.sleep(0)
    task.cancel()
    step.release.set()
    with anyio.fail_after(5), pytest.raises(BaseException) as caught:
        await task
    return caught.value


async def _canceled_by_a_scope(
    call: Coroutine[Any, Any, Any], step: _StepHeld, scopes: list[anyio.CancelScope]
) -> BaseException | None:
    """Run ``call`` inside an anyio scope that the test cancels while a settlement step is held.

    ``scopes`` receives the scope once it is open, since a scope is cancelled from the task that opened it.
    Returns what escaped the scope, which is nothing when the scope caught the cancellation it asked for.
    """
    escaped: list[BaseException] = []

    async def request() -> None:
        try:
            with anyio.CancelScope() as scope:
                scopes.append(scope)
                await call
        except BaseException as exc:
            escaped.append(exc)
            raise

    task = asyncio.create_task(request())
    with anyio.fail_after(5):
        await asyncio.wait_for(step.held.wait(), 5)
        # Cancelled from this task, which a scope cancelled from inside itself would not be.
        scopes[0].cancel()
        step.release.set()
        try:
            await task
        except BaseException as exc:
            escaped.append(exc)
    return escaped[0] if escaped else None


@pytest.mark.asyncio
@pytest.mark.parametrize("dropped_at", ["usage", "funding", "hold"])
async def test_a_call_canceled_after_the_provider_answered_is_still_charged(dropped_at: str) -> None:
    """A client that leaves while a settlement step runs still leaves the call billed.

    A plain ``task.cancel()`` is what a server raises when its client hangs up, and it goes through an anyio
    shield: with nothing but a shield around the step, the write it lands on stops part way through.
    """
    held = _Held(dropped_at)

    with held.patched():
        caught = await _dropped_by_its_client(held.search(), held.step)

    assert type(caught) is asyncio.CancelledError
    _assert_billed_once(held.ledger, held.gates)


@pytest.mark.asyncio
@pytest.mark.parametrize("dropped_at", ["usage", "funding", "hold"])
async def test_a_call_canceled_twice_after_the_provider_answered_is_still_charged(dropped_at: str) -> None:
    """A second cancellation, landing once the first has, does not take the settlement with it."""
    held = _Held(dropped_at)

    with held.patched():
        caught = await _canceled_twice_by_its_client(held.search(), held.step)

    assert type(caught) is asyncio.CancelledError
    _assert_billed_once(held.ledger, held.gates)


@pytest.mark.asyncio
@pytest.mark.parametrize("dropped_at", ["usage", "funding", "hold"])
async def test_a_call_canceled_by_an_anyio_scope_after_the_provider_answered_is_still_charged(
    dropped_at: str,
) -> None:
    """The same hang-up as Starlette raises it: an anyio scope cancelled while a settlement step runs.

    The scope asked for the cancellation, so its exit catches it once the request has settled, and the call
    raises nothing past it.
    """
    held = _Held(dropped_at)
    scopes: list[anyio.CancelScope] = []

    with held.patched():
        escaped = await _canceled_by_a_scope(held.search(), held.step, scopes)

    assert escaped is None, escaped
    assert scopes[0].cancel_called is True
    assert scopes[0].cancelled_caught is True
    _assert_billed_once(held.ledger, held.gates)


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


@pytest.mark.asyncio
async def test_a_call_whose_client_never_leaves_settles_every_step_once() -> None:
    """The work runs to its end whether or not a client stays, and nothing is held back for a cancellation."""
    ledger, gates = _Ledger(), _Gates()

    outcome = await _search(ledger=ledger, gates=gates)

    assert outcome.response.search_tool == "fake-search"
    _assert_billed_once(ledger, gates)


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


def _served_by_the_organizations_key() -> _Policies:
    """A workspace whose organization brought a Tavily key, which serves its unnamed searches."""
    key = WebSearchCredential(provider="tavily", source=WebToolCredentialSource.ORG, api_key="tvly-ours")
    return _Policies(
        ResolvedWebSearchConfig(
            enabled=True,
            max_results=None,
            purpose_hint=None,
            allowed_domains=None,
            blocked_domains=None,
            provider_options=None,
            authorized_tools=None,
            credential=key,
        )
    )


@pytest.mark.asyncio
async def test_a_search_the_organizations_key_serves_is_admitted_as_the_picked_tool_and_recorded_as_web_search() -> (
    None
):
    accounts, ledger, gates = _Accounts(), _Ledger(), _Gates()

    async def run() -> _Result:
        return _Result(_RESPONSE, None)

    await _search(
        tool=None,
        accounts=accounts,
        ledger=ledger,
        gates=gates,
        policies=_served_by_the_organizations_key(),
        run=run,
        web_search_default_tool="fake-search",
    )

    assert accounts.checked == [("fake", "fake-search")]
    assert gates.admitted == [("fake", "fake-search")]
    assert ledger.held_on == ["fake"]
    assert gates.tracked == ["web_search"]
    (row,) = gates.rows
    assert (row.status, row.model, row.provider, row.deployment_paid) == ("success", "web_search", "tavily", False)
    # The organization's own account ran the search, so its funds are not asked for.
    assert ("admit_funding",) not in ledger.steps


@pytest.mark.asyncio
async def test_a_refused_search_is_recorded_as_the_picked_tool_though_the_organizations_key_would_serve_it() -> None:
    ledger, gates = _Ledger(rate=None), _Gates()

    with pytest.raises(DirectToolCallError) as refused:
        await _search(
            tool=None,
            ledger=ledger,
            gates=gates,
            policies=_served_by_the_organizations_key(),
            web_search_default_tool="fake-search",
            require_pricing=True,
        )

    assert refused.value.status_code == 402
    assert gates.tracked == []
    (row,) = gates.rows
    assert (row.status_code, row.model, row.provider) == (402, "fake-search", "fake")


@pytest.mark.asyncio
async def test_a_named_search_is_recorded_as_its_tool_though_the_organization_has_a_key() -> None:
    gates = _Gates()

    outcome = await _search(gates=gates, policies=_served_by_the_organizations_key())

    assert outcome.response.search_tool == "fake-search"
    assert gates.tracked == ["fake-search"]
    (row,) = gates.rows
    assert (row.model, row.provider, row.deployment_paid) == ("fake-search", "fake", True)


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
async def test_a_provider_failure_whose_usage_row_fails_is_still_a_502_with_a_refund() -> None:
    ledger, gates = _Ledger(), _Gates(failing_writer=ConnectionRefusedError("the log database is gone"))
    failing = {"provider_options": {"error": "http_error", "error_status": 503}}

    with pytest.raises(DirectToolCallError) as failed:
        await _search(ledger=ledger, gates=gates, request=failing)

    assert failed.value.status_code == 502
    assert ledger.steps[-1] == ("refund", "hold")


@pytest.mark.asyncio
async def test_a_provider_failure_canceled_while_its_row_is_written_is_still_refunded() -> None:
    ledger, gates = _Ledger(), _Gates()
    writing, refunding, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    record, refund = gates.record, ledger.refund

    async def wedged_record(usage: DirectToolUsage) -> None:
        writing.set()
        await release.wait()
        await record(usage)

    async def wedged_refund(hold: object) -> None:
        refunding.set()
        await asyncio.sleep(0.01)
        await refund(hold)

    gates.record = wedged_record  # type: ignore[method-assign]
    ledger.refund = wedged_refund  # type: ignore[method-assign]
    failing = {"provider_options": {"error": "http_error", "error_status": 503}}
    task = asyncio.create_task(_search(ledger=ledger, gates=gates, request=failing))
    await asyncio.wait_for(writing.wait(), 5)
    task.cancel()
    release.set()
    await asyncio.wait_for(refunding.wait(), 5)
    # A cancel scope cancels again at every await, so the refund itself is cancelled too.
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert ledger.steps[-1] == ("refund", "hold")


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


@pytest.mark.asyncio
async def test_a_tool_refusal_persists_the_same_funding_reason_it_returns() -> None:
    from gateway.core.error_codes import error_reason_of
    from gateway.ports.billing_port import InsufficientFundsError
    from gateway.repositories.usage_and_telemetry.usage_log_repository import new_usage_row

    ledger, gates = _Ledger(funding=InsufficientFundsError(Decimal(0), reason="plan_stopped")), _Gates()
    with pytest.raises(DirectToolCallError) as refused:
        await _search(ledger=ledger, gates=gates)
    [usage] = gates.rows
    row = new_usage_row(**vars(usage))
    assert row.error_code == "insufficient_funds"
    assert row.error_reason == error_reason_of(refused.value.headers) == "plan_stopped"
