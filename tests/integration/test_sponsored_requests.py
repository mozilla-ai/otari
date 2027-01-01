"""A request on terms the billing port offers is served without funds once, and otherwise refused as unfunded.

A probe overlay binds a billing port that offers terms to an organization with no
funds: a forced model, a cap on the output and one claim. The probe keeps what the
gateway asked of it (offers, claims, releases, charges), so each case names the
call it expects or forbids. The fleet serves ``openai`` and nothing else.
"""

import asyncio
import itertools
import sys
from collections.abc import AsyncIterator, Callable, Generator
from decimal import Decimal
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from any_llm.types.completion import (
    ChatCompletionChunk,
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
    ChunkChoice,
)
from fastapi import status
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.core.error_codes import ERROR_CODE_HEADER, INSUFFICIENT_FUNDS
from gateway.models.usage import UsageLog
from gateway.services.catalog import OfferingRow, build_selector_index, reset_selector_index, set_selector_index
from gateway.services.secret_box import generate_secret_key

from .conftest import ALL_KEY_SCOPES, build_test_client
from .test_deployment_paid_billing import MASTER, USAGE, _completion, _price, _provider
from .test_messages_route_dispatch import _text_response
from .test_responses_route_dispatch import _response

MODULE = "probe_sponsored"
PROBE_BOOTSTRAP = """
from decimal import Decimal

from gateway.container import Container
from gateway.ports.billing_port import BillingPort, InsufficientFundsError, Sponsorship
from gateway.ports.model_provider_port import HostedCredential, ModelProviderPort

OFFERED = []  # Every SponsorshipRequest the gateway showed the port.
CLAIMS = []  # Every claim that was taken.
CLAIM_CALLS = []  # Every claim that was asked for, taken or refused.
RELEASES = []  # Every release asked for.
CHARGES = []  # Every charge, with the keyword it arrived on.
GATES = []  # Every funds gate the gateway ran.
EXPLAINED = []  # Every (rule, reason) the gateway asked the port to explain a refusal by.
STATE = {
    "offer": True,
    "terms": True,
    "model": "openai:gpt-4o",
    "grants": 1,
    "ceiling": None,
    "max_output_tokens": 20000,
    "max_prompt_chars": 4000,
    "url": "https://billing.invalid/add",
    "response_provider": "openai",
    "implementation": None,
    "note": None,
}


class Fleet:
    def __init__(self, session):
        del session

    async def resolve_hosted_credential(self, *, organization_id, workspace_id, provider, model):
        if provider != "openai":
            return None
        return HostedCredential(
            api_key="fleet-key",
            api_base=None,
            response_provider=STATE["response_provider"],
            implementation=STATE["implementation"],
        )

    async def get_hosted_models(self, *, organization_id):
        return {"openai": None}


class ProbeBilling:
    def __init__(self, session):
        self.session = session

    async def apply_due_credit(self, *, organization_id):
        pass

    async def require_funds_on_deposit(self, *, organization_id, billed, tools, actor_user_id, api_key_id=None):
        GATES.append(str(organization_id))
        raise InsufficientFundsError(Decimal("0"), action_url=STATE["url"], reason=STATE.get("reason"))

    async def has_funds_on_deposit(self, *, organization_id, billed, tools, actor_user_id):
        return False

    async def concurrency_limit(self, *, organization_id, billed, actor_user_id):
        return None

    async def hold(self, *, organization_id, amount, hold_id):
        pass

    async def hold_for_call(self, *, organization_id, amount, billed, actor_user_id, api_key_id, lasts, hold_id):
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
        CHARGES.append(
            {"organization": str(organization_id), "amount": amount, "key": idempotency_key, "sponsored": sponsored}
        )

    async def offers_sponsorship(self):
        return STATE["offer"]

    async def file_allowance(self, *, organization_id, actor_user_id):
        return None

    async def sponsor_request(self, request):
        OFFERED.append(request)
        if not STATE["terms"]:
            return None
        return Sponsorship(
            model=STATE["model"],
            max_output_tokens=STATE["max_output_tokens"],
            max_prompt_chars=STATE["max_prompt_chars"],
            claim="grant",
        )

    async def explain_declined_sponsorship(self, *, organization_id, rule, reason):
        EXPLAINED.append((rule, reason))
        return STATE["note"]

    async def claim_sponsorship(self, *, organization_id, claim, request_id, worst_case):
        CLAIM_CALLS.append({"claim": claim, "request_id": request_id, "worst_case": worst_case})
        if STATE["grants"] <= 0 or (STATE["ceiling"] is not None and worst_case > STATE["ceiling"]):
            raise InsufficientFundsError(Decimal("0"), action_url=STATE["url"], reason=STATE.get("reason"))
        STATE["grants"] -= 1
        CLAIMS.append({"claim": claim, "request_id": request_id, "worst_case": worst_case})

    async def release_sponsorship(self, *, organization_id, claim, request_id):
        RELEASES.append(request_id)
        STATE["grants"] += 1


def register(container: Container) -> None:
    container.bind(ModelProviderPort, Fleet)
    container.bind(BillingPort, ProbeBilling)
"""
_NAMES = (f"{MODULE}_{n}" for n in itertools.count())
FORCED = "openai:gpt-4o"
ASKED = "openai:gpt-4o-mini"
CAP = 20000
CATALOG_ID = "acme/gpt-pair"
_HI = [{"role": "user", "content": "Hi"}]


@pytest.fixture(autouse=True)
def _no_ambient_provider_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def sponsored(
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
        providers={"anthropic": {"api_key": "sk-ant"}},
        provider_endpoints_enabled=True,
        bootstrap=f"{name}:register",
        streaming_first_chunk_hold_ms=50,
    )
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    try:
        for client in build_test_client(config):
            probe = sys.modules[name]
            yield client, probe
    finally:
        sys.modules.pop(name, None)


def _world(client: TestClient, *, max_budget: float = 100.0, allowed_models: list[str] | None = None) -> dict[str, str]:
    for model in (FORCED, ASKED):
        _price(client, model)
    budget = client.post(f"{API_ROOT}/budgets", json={"max_budget": max_budget}, headers=MASTER)
    assert budget.status_code == status.HTTP_200_OK, budget.text
    user = client.post(
        f"{API_ROOT}/users", json={"user_id": "billed", "budget_id": budget.json()["budget_id"]}, headers=MASTER
    )
    assert user.status_code == status.HTTP_200_OK, user.text
    body: dict[str, Any] = {"scopes": ALL_KEY_SCOPES, "key_name": "billed", "user_id": "billed"}
    if allowed_models is not None:
        body["allowed_models"] = allowed_models
    created = client.post(f"{API_ROOT}/keys", json=body, headers=MASTER)
    assert created.status_code == status.HTTP_200_OK, created.text
    return {API_KEY_HEADER: f"Bearer {created.json()['key']}"}


def _chat(
    client: TestClient, headers: dict[str, str], *, provider: AsyncMock | None = None, **fields: Any
) -> tuple[Any, AsyncMock]:
    upstream = provider or AsyncMock(side_effect=lambda **kwargs: _completion(kwargs["model"].split(":", 1)[1]))
    body = {"model": ASKED, "messages": _HI, **fields}
    with patch("gateway.api.routes.chat.acompletion", new=upstream):
        response = client.post(f"{API_ROOT}/chat/completions", json=body, headers=headers)
        response.read()
    return response, upstream


def _rows(make_session: Callable[[], Session]) -> list[UsageLog]:
    with make_session() as db:
        rows = list(db.scalars(select(UsageLog).where(UsageLog.user_id == "billed").order_by(UsageLog.timestamp)))
        db.expunge_all()
    return rows


def _assert_refused_as_unfunded(response: Any, probe: ModuleType) -> None:
    """What ``otari setup`` reads an unfunded account by: the code and URL headers, and the words of the detail."""
    assert response.status_code == status.HTTP_402_PAYMENT_REQUIRED, response.text
    assert response.headers["Otari-Error-Code"] == "insufficient_funds"
    assert response.headers[ERROR_CODE_HEADER] == INSUFFICIENT_FUNDS
    assert response.headers["Otari-Billing-Url"] == probe.STATE["url"]
    detail = response.json()["detail"]
    assert "Insufficient funds" in detail
    assert f"Add funds at {probe.STATE['url']}" in detail


def test_a_first_text_request_is_served_on_the_forced_model_without_a_funds_gate(
    sponsored: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    client, probe = sponsored
    headers = _world(client)

    response, upstream = _chat(client, headers)

    assert response.status_code == status.HTTP_200_OK, response.text
    assert upstream.call_args.kwargs["model"] == FORCED
    assert upstream.call_args.kwargs["api_key"] == "fleet-key"
    assert upstream.call_args.kwargs["max_tokens"] == CAP
    assert probe.GATES == []
    assert len(probe.CLAIMS) == 1
    (row,) = _rows(db_session_factory)
    # The caller's own model stays on the row, beside the one that served it.
    assert (row.requested_model, row.model, row.deployment_paid) == (ASKED, "gpt-4o", True)
    (charge,) = probe.CHARGES
    assert charge["sponsored"] is True
    assert isinstance(charge["key"], str)


@pytest.mark.parametrize(
    ("asked", "sent"),
    [(None, CAP), (CAP * 3, CAP), (100, 100)],
    ids=["none sent", "above the cap", "below the cap"],
)
def test_the_output_is_held_to_the_cap_whatever_the_caller_asked(
    sponsored: tuple[TestClient, ModuleType], asked: int | None, sent: int
) -> None:
    client, _probe = sponsored
    headers = _world(client)

    fields: dict[str, Any] = {} if asked is None else {"max_tokens": asked}

    response, upstream = _chat(client, headers, **fields)

    assert response.status_code == status.HTTP_200_OK, response.text
    assert upstream.call_args.kwargs["max_tokens"] == sent


def test_a_streamed_request_is_held_to_the_cap_too(sponsored: tuple[TestClient, ModuleType]) -> None:
    client, probe = sponsored
    headers = _world(client)
    seen: list[dict[str, Any]] = []

    async def acompletion(**kwargs: Any) -> Any:
        seen.append(kwargs)
        return await _provider("gpt-4o", stream=True)(**kwargs)

    response, _ = _chat(client, headers, provider=AsyncMock(side_effect=acompletion), stream=True, max_tokens=CAP * 3)

    assert response.status_code == status.HTTP_200_OK, response.text
    assert seen[0]["max_tokens"] == CAP
    assert len(probe.CLAIMS) == 1


def test_messages_and_responses_are_held_to_the_cap_under_their_own_field(
    sponsored: tuple[TestClient, ModuleType],
) -> None:
    client, probe = sponsored
    headers = _world(client)
    seen: dict[str, dict[str, Any]] = {}

    async def amessages(kwargs: dict[str, Any], **_: Any) -> Any:
        seen["messages"] = kwargs
        return _text_response()

    async def aresponses(**kwargs: Any) -> Any:
        seen["responses"] = kwargs
        return _response()

    with (
        # An OpenAI model is served on its Responses API, which is where the Messages route sends it.
        patch("gateway.services.inference._messages_responses_bridge.amessages_via_responses", new=amessages),
        patch("gateway.api.routes.responses.aresponses", new=aresponses),
    ):
        first = client.post(
            f"{API_ROOT}/messages", json={"model": ASKED, "max_tokens": CAP * 3, "messages": _HI}, headers=headers
        )
        probe.STATE["grants"] = 1
        second = client.post(f"{API_ROOT}/responses", json={"model": ASKED, "input": "hi"}, headers=headers)

    assert first.status_code == status.HTTP_200_OK, first.text
    assert second.status_code == status.HTTP_200_OK, second.text
    assert seen["messages"]["max_tokens"] == CAP
    assert seen["responses"]["max_output_tokens"] == CAP
    assert len(probe.CLAIMS) == 2


def test_a_second_request_is_refused_as_an_unfunded_one_and_the_port_is_asked_again(
    sponsored: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    client, probe = sponsored
    headers = _world(client)
    first, _ = _chat(client, headers)
    assert first.status_code == status.HTTP_200_OK, first.text

    second, upstream = _chat(client, headers)

    _assert_refused_as_unfunded(second, probe)
    upstream.assert_not_awaited()
    assert len(probe.CLAIMS) == 1
    assert len(probe.CLAIM_CALLS) == 2
    assert [(row.status, row.requested_model) for row in _rows(db_session_factory)] == [
        ("success", ASKED),
        ("error", ASKED),
    ]
    # The refusal says why it is a 402, which the setup guide reads to tell funds from pricing.
    assert [row.error_code for row in _rows(db_session_factory)] == [None, "insufficient_funds"]


@pytest.mark.parametrize(
    "fields",
    [
        {"tools": [{"type": "web_search_20250305", "name": "web_search"}]},
        {
            "tools": [
                {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}},
                {"type": "web_search_20250305", "name": "web_search"},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}
            ]
        },
        {"n": 2},
        {"messages": [{"role": "user", "content": "x" * 5000}]},
    ],
    ids=["provider keyword", "function beside a provider keyword", "media", "two choices", "over the prompt cap"],
)
def test_a_request_the_terms_cannot_cover_is_refused_as_unfunded_and_claims_nothing(
    sponsored: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session], fields: dict[str, Any]
) -> None:
    client, probe = sponsored
    headers = _world(client)

    response, upstream = _chat(client, headers, **fields)

    _assert_refused_as_unfunded(response, probe)
    upstream.assert_not_awaited()
    assert probe.CLAIM_CALLS == []
    assert probe.CHARGES == []
    (row,) = _rows(db_session_factory)
    assert (row.status_code, row.requested_model) == (402, ASKED)


_FUNCTION = {
    "type": "function",
    "function": {
        "name": "lookup",
        "description": "Look a thing up in the page's own data",
        "parameters": {"type": "object", "properties": {"id": {"type": "string"}}},
    },
}


def _tool_call_stream(model: str) -> AsyncMock:
    """A stream whose only output is a tool call, as an agentic app's first reply is."""

    async def acompletion(**kwargs: Any) -> Any:
        async def chunks() -> AsyncIterator[ChatCompletionChunk]:
            call = ChoiceDeltaToolCall(
                index=0,
                id="call_1",
                type="function",
                function=ChoiceDeltaToolCallFunction(name="lookup", arguments="{}"),
            )
            yield ChatCompletionChunk(
                id="chunk-1",
                object="chat.completion.chunk",
                created=0,
                model=model,
                choices=[
                    ChunkChoice(
                        index=0, delta=ChoiceDelta(role="assistant", tool_calls=[call]), finish_reason="tool_calls"
                    )
                ],
            )
            yield ChatCompletionChunk(
                id="chunk-1", object="chat.completion.chunk", created=0, model=model, choices=[], usage=USAGE
            )

        return chunks()

    return AsyncMock(side_effect=acompletion)


def test_functions_the_caller_runs_are_served_on_the_terms_and_reach_the_provider_unchanged(
    sponsored: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    client, probe = sponsored
    headers = _world(client)

    response, upstream = _chat(client, headers, tools=[_FUNCTION], tool_choice="auto")

    assert response.status_code == status.HTTP_200_OK, response.text
    assert upstream.call_args.kwargs["model"] == FORCED
    assert upstream.call_args.kwargs["tools"] == [_FUNCTION]
    assert upstream.call_args.kwargs["max_tokens"] == CAP
    assert len(probe.CLAIMS) == 1
    assert probe.GATES == []
    (row,) = _rows(db_session_factory)
    assert (row.status, row.requested_model, row.deployment_paid) == ("success", ASKED, True)
    (charge,) = probe.CHARGES
    assert charge["sponsored"] is True


def test_a_streamed_request_whose_only_output_is_a_tool_call_is_served_charged_and_keeps_the_grant_spent(
    sponsored: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    client, probe = sponsored
    headers = _world(client)

    response, upstream = _chat(
        client,
        headers,
        provider=_tool_call_stream("gpt-4o"),
        stream=True,
        tools=[_FUNCTION],
        tool_choice="auto",
        max_tokens=CAP * 3,
    )

    assert response.status_code == status.HTTP_200_OK, response.text
    assert "call_1" in response.text
    assert upstream.call_args.kwargs["tools"] == [_FUNCTION]
    assert upstream.call_args.kwargs["max_tokens"] == CAP
    assert len(probe.CLAIMS) == 1
    assert probe.RELEASES == []
    (row,) = _rows(db_session_factory)
    assert (row.status, row.requested_model, row.deployment_paid) == ("success", ASKED, True)
    (charge,) = probe.CHARGES
    assert charge["sponsored"] is True

    # The follow-up that carries the tool's result is a second request, and the grant is spent.
    follow_up, again = _chat(client, headers, tools=[_FUNCTION])
    _assert_refused_as_unfunded(follow_up, probe)
    again.assert_not_awaited()


def _failing_stream(model: str, *, text: str | None, late: bool) -> AsyncMock:
    """A stream that opens, optionally says ``text`` (with its usage), and then errors.

    ``late`` makes the error arrive after the first-chunk hold has given up waiting, so the
    client already holds a 200 and the failure can only reach it as a stream event.
    """

    async def acompletion(**kwargs: Any) -> Any:
        async def chunks() -> AsyncIterator[ChatCompletionChunk]:
            if late:
                await asyncio.sleep(0.3)
            if text is not None:
                yield ChatCompletionChunk(
                    id="chunk-1",
                    object="chat.completion.chunk",
                    created=0,
                    model=model,
                    choices=[ChunkChoice(index=0, delta=ChoiceDelta(role="assistant", content=text))],
                    usage=USAGE,
                )
            raise RuntimeError("upstream broke")

        return chunks()

    return AsyncMock(side_effect=acompletion)


def test_a_stream_the_provider_fails_before_any_output_hands_the_grant_back_and_the_next_request_is_served(
    sponsored: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    client, probe = sponsored
    headers = _world(client)

    failed, _ = _chat(client, headers, provider=_failing_stream("gpt-4o", text=None, late=True), stream=True)

    assert failed.status_code == status.HTTP_200_OK, failed.text
    assert "An error occurred during streaming" in failed.text
    assert len(probe.CLAIMS) == 1
    assert len(probe.RELEASES) == 1
    assert probe.CHARGES == []

    again, upstream = _chat(client, headers, provider=_tool_call_stream("gpt-4o"), stream=True)

    assert again.status_code == status.HTTP_200_OK, again.text
    assert upstream.call_args.kwargs["model"] == FORCED
    assert len(probe.CLAIMS) == 2
    assert len(probe.RELEASES) == 1


def test_a_stream_the_provider_fails_after_output_keeps_the_grant_spent_and_charges_it(
    sponsored: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    client, probe = sponsored
    headers = _world(client)

    failed, _ = _chat(client, headers, provider=_failing_stream("gpt-4o", text="Hel", late=False), stream=True)

    assert failed.status_code == status.HTTP_200_OK, failed.text
    assert "Hel" in failed.text
    assert probe.RELEASES == []
    (charge,) = probe.CHARGES
    assert charge["sponsored"] is True

    follow_up, again = _chat(client, headers, stream=True)
    _assert_refused_as_unfunded(follow_up, probe)
    again.assert_not_awaited()


def test_a_messages_and_a_responses_request_declaring_functions_are_served_on_the_terms(
    sponsored: tuple[TestClient, ModuleType],
) -> None:
    client, probe = sponsored
    headers = _world(client)
    seen: dict[str, dict[str, Any]] = {}

    async def amessages(kwargs: dict[str, Any], **_: Any) -> Any:
        seen["messages"] = kwargs
        return _text_response()

    async def aresponses(**kwargs: Any) -> Any:
        seen["responses"] = kwargs
        return _response()

    with (
        patch("gateway.services.inference._messages_responses_bridge.amessages_via_responses", new=amessages),
        patch("gateway.api.routes.responses.aresponses", new=aresponses),
    ):
        first = client.post(
            f"{API_ROOT}/messages",
            json={
                "model": ASKED,
                "max_tokens": 100,
                "messages": _HI,
                "tools": [{"name": "lookup", "description": "x", "input_schema": {"type": "object"}}],
            },
            headers=headers,
        )
        probe.STATE["grants"] = 1
        second = client.post(
            f"{API_ROOT}/responses",
            json={
                "model": ASKED,
                "input": "hi",
                "tools": [{"type": "function", "name": "lookup", "parameters": {"type": "object"}}],
            },
            headers=headers,
        )

    assert first.status_code == status.HTTP_200_OK, first.text
    assert second.status_code == status.HTTP_200_OK, second.text
    assert len(probe.CLAIMS) == 2


def test_a_request_carrying_a_tool_result_tells_the_port_it_continues_a_tool_call_on_every_dialect(
    sponsored: tuple[TestClient, ModuleType],
) -> None:
    client, probe = sponsored
    headers = _world(client)
    call = {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
    first_chat = [{"role": "user", "content": "Hi"}]
    chat_turn = [
        *first_chat,
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
    ]

    async def amessages(kwargs: dict[str, Any], **_: Any) -> Any:
        return _text_response()

    async def aresponses(**kwargs: Any) -> Any:
        return _response()

    def seen() -> list[bool]:
        return [request.invocation.continues_tool_call for request in probe.OFFERED]

    with (
        patch("gateway.services.inference._messages_responses_bridge.amessages_via_responses", new=amessages),
        patch("gateway.api.routes.responses.aresponses", new=aresponses),
    ):
        for grants in range(6):
            probe.STATE["grants"] = 1
            if grants == 0:
                _chat(client, headers, messages=first_chat, tools=[_FUNCTION])
            elif grants == 1:
                _chat(client, headers, messages=chat_turn, tools=[_FUNCTION], stream=False)
            elif grants == 2:
                client.post(
                    f"{API_ROOT}/messages",
                    json={
                        "model": ASKED,
                        "max_tokens": 100,
                        "tools": [{"name": "lookup", "description": "x", "input_schema": {"type": "object"}}],
                        "messages": [
                            {"role": "user", "content": "Hi"},
                            {
                                "role": "assistant",
                                "content": [{"type": "tool_use", "id": "t1", "name": "lookup", "input": {}}],
                            },
                            {
                                "role": "user",
                                "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}],
                            },
                        ],
                    },
                    headers=headers,
                )
            elif grants == 3:
                client.post(
                    f"{API_ROOT}/responses",
                    json={
                        "model": ASKED,
                        "tools": [{"type": "function", "name": "lookup", "parameters": {"type": "object"}}],
                        "input": [
                            {"role": "user", "content": "Hi"},
                            {"type": "function_call", "call_id": "c1", "name": "lookup", "arguments": "{}"},
                            {"type": "function_call_output", "call_id": "c1", "output": "ok"},
                        ],
                    },
                    headers=headers,
                )
            elif grants == 4:
                _chat(client, headers, messages=[*chat_turn, {"role": "assistant", "content": "Done"}, *first_chat])
            else:
                output = {"type": "function_call_output", "call_id": "c1", "output": "ok"}
                _chat(client, headers, messages=first_chat, tools=[_FUNCTION], input=[output])

    assert seen() == [False, True, True, True, False, False]


def test_a_refusal_for_funds_names_the_rule_that_kept_the_request_off_the_terms_when_the_port_says_to(
    sponsored: tuple[TestClient, ModuleType], caplog: pytest.LogCaptureFixture
) -> None:
    client, probe = sponsored
    probe.STATE["note"] = "Your free request was not used."
    headers = _world(client)

    with caplog.at_level("INFO", logger="gateway"):
        response, upstream = _chat(
            client, headers, tools=[_FUNCTION, {"type": "web_search_20250305", "name": "web_search"}]
        )

    _assert_refused_as_unfunded(response, probe)
    assert response.json()["detail"].startswith("Your free request was not used. Insufficient funds")
    upstream.assert_not_awaited()
    (rule, reason) = probe.EXPLAINED[0]
    assert rule == "gateway_run_tools"
    assert "web search" in reason
    assert probe.CLAIM_CALLS == []
    assert "kept off sponsored terms by rule gateway_run_tools" in caplog.text


def test_a_tool_calls_follow_up_the_port_offers_no_terms_for_is_refused_with_the_ports_note_on_its_turn(
    sponsored: tuple[TestClient, ModuleType],
) -> None:
    client, probe = sponsored
    probe.STATE["terms"] = False
    probe.STATE["note"] = "Your free first turn is used."
    headers = _world(client)
    call = {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
    follow_up = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
    ]

    plain, _ = _chat(client, headers)
    response, upstream = _chat(client, headers, messages=follow_up, tools=[_FUNCTION])

    _assert_refused_as_unfunded(plain, probe)
    assert plain.json()["detail"].startswith("Insufficient funds")
    _assert_refused_as_unfunded(response, probe)
    assert response.json()["detail"].startswith("Your free first turn is used. Insufficient funds")
    upstream.assert_not_awaited()
    assert [rule for rule, _ in probe.EXPLAINED] == ["continuation_not_covered"]


def test_a_continuation_carrying_the_whole_tool_history_is_offered_terms_within_the_prompt_cap_and_declined_past_it(
    sponsored: tuple[TestClient, ModuleType],
) -> None:
    client, probe = sponsored
    probe.STATE["max_prompt_chars"] = 32_768
    probe.STATE["grants"] = 3
    headers = _world(client)
    call = {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": '{"q":"hours"}'}}

    def turn(result: str) -> list[dict[str, Any]]:
        return [
            {"role": "system", "content": "You are the front desk of a small business. " * 60},
            {"role": "user", "content": "What time do you open on Sunday?"},
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "call_1", "content": result},
        ]

    within, _ = _chat(client, headers, messages=turn("x" * 2_000), tools=[_FUNCTION], stream=False)
    over, _ = _chat(client, headers, messages=turn("x" * 40_000), tools=[_FUNCTION], stream=False)

    assert within.status_code == status.HTTP_200_OK, within.text
    _assert_refused_as_unfunded(over, probe)
    assert [rule for rule, _ in probe.EXPLAINED] == ["prompt_too_large"]
    assert [request.invocation.continues_tool_call for request in probe.OFFERED] == [True, True]


def test_a_refusal_for_funds_is_left_as_it_was_when_the_port_has_nothing_to_add(
    sponsored: tuple[TestClient, ModuleType],
) -> None:
    client, probe = sponsored
    headers = _world(client)

    response, _ = _chat(client, headers, n=2)

    _assert_refused_as_unfunded(response, probe)
    assert response.json()["detail"].startswith("Insufficient funds")
    assert [rule for rule, _ in probe.EXPLAINED] == ["many_choices"]


def test_a_prompt_over_the_terms_cap_is_logged_when_it_is_declined_and_named_in_the_refusal(
    sponsored: tuple[TestClient, ModuleType], caplog: pytest.LogCaptureFixture
) -> None:
    client, probe = sponsored
    probe.STATE["note"] = "Your free request was not used."
    headers = _world(client)

    with caplog.at_level("INFO", logger="gateway"):
        response, _ = _chat(client, headers, messages=[{"role": "user", "content": "x" * 5000}])

    _assert_refused_as_unfunded(response, probe)
    assert [rule for rule, _ in probe.EXPLAINED] == ["prompt_too_large"]
    assert "Sponsored terms offered but declined" in caplog.text
    assert probe.EXPLAINED[0][1].startswith("has 5,")


@pytest.mark.parametrize(
    ("asked", "sent"), [("none", "low"), ("minimal", "low"), ("high", "high"), ("medium", "medium"), ("auto", None)]
)
def test_the_setup_clis_test_request_is_served_with_its_reasoning_effort_read_on_the_forced_models_scale(
    sponsored: tuple[TestClient, ModuleType], asked: str, sent: str | None
) -> None:
    client, probe = sponsored
    headers = _world(client)

    response, upstream = _chat(client, headers, max_tokens=100, reasoning_effort=asked)

    assert response.status_code == status.HTTP_200_OK, response.text
    assert upstream.call_args.kwargs["model"] == FORCED
    assert upstream.call_args.kwargs["max_tokens"] == 100
    assert upstream.call_args.kwargs.get("reasoning_effort") == sent
    assert len(probe.CLAIMS) == 1


def test_a_streamed_request_and_a_responses_request_have_their_reasoning_read_on_the_scale_too(
    sponsored: tuple[TestClient, ModuleType],
) -> None:
    client, probe = sponsored
    headers = _world(client)
    seen: list[dict[str, Any]] = []

    async def acompletion(**kwargs: Any) -> Any:
        seen.append(kwargs)
        return await _provider("gpt-4o", stream=True)(**kwargs)

    streamed, _ = _chat(
        client, headers, provider=AsyncMock(side_effect=acompletion), stream=True, reasoning_effort="none"
    )

    async def aresponses(**kwargs: Any) -> Any:
        seen.append(kwargs)
        return _response()

    probe.STATE["grants"] = 1
    with patch("gateway.api.routes.responses.aresponses", new=aresponses):
        second = client.post(
            f"{API_ROOT}/responses",
            json={"model": ASKED, "input": "hi", "reasoning": {"effort": "none", "summary": "auto"}},
            headers=headers,
        )

    assert streamed.status_code == status.HTTP_200_OK, streamed.text
    assert second.status_code == status.HTTP_200_OK, second.text
    assert seen[0]["reasoning_effort"] == "low"
    assert seen[1]["reasoning"] == {"effort": "low"}


def test_a_port_that_offers_nothing_is_never_shown_the_request(sponsored: tuple[TestClient, ModuleType]) -> None:
    client, probe = sponsored
    probe.STATE["offer"] = False
    headers = _world(client)

    response, _ = _chat(client, headers)

    _assert_refused_as_unfunded(response, probe)
    assert probe.OFFERED == []


def test_terms_the_keys_allow_list_excludes_leave_the_request_on_the_model_the_caller_named(
    sponsored: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    client, probe = sponsored
    headers = _world(client, allowed_models=[ASKED])

    response, upstream = _chat(client, headers)

    _assert_refused_as_unfunded(response, probe)
    upstream.assert_not_awaited()
    assert probe.CLAIM_CALLS == []
    (row,) = _rows(db_session_factory)
    assert (row.requested_model, row.status_code) == (ASKED, 402)


def test_terms_on_a_credential_the_deployment_does_not_pay_for_are_never_claimed(
    sponsored: tuple[TestClient, ModuleType],
) -> None:
    client, probe = sponsored
    probe.STATE["model"] = "anthropic:claude-opus-4"
    headers = _world(client)
    _price(client, "anthropic:claude-opus-4")

    response, upstream = _chat(client, headers)

    assert response.status_code == status.HTTP_402_PAYMENT_REQUIRED, response.text
    upstream.assert_not_awaited()
    assert probe.CLAIM_CALLS == []
    assert probe.CHARGES == []


def test_a_request_the_budget_refuses_claims_nothing(sponsored: tuple[TestClient, ModuleType]) -> None:
    client, probe = sponsored
    headers = _world(client, max_budget=0.0)

    response, upstream = _chat(client, headers)

    assert response.status_code == status.HTTP_403_FORBIDDEN, response.text
    upstream.assert_not_awaited()
    assert probe.CLAIM_CALLS == []


def test_a_claim_over_the_ports_ceiling_is_refused_and_leaves_the_grant(
    sponsored: tuple[TestClient, ModuleType],
) -> None:
    client, probe = sponsored
    probe.STATE["ceiling"] = Decimal("1")
    headers = _world(client)

    response, upstream = _chat(client, headers)

    _assert_refused_as_unfunded(response, probe)
    upstream.assert_not_awaited()
    assert probe.CLAIMS == []
    assert probe.STATE["grants"] == 1
    # $1,000 per million tokens on the full cap, which is what the claim was priced at.
    assert Decimal("20") <= probe.CLAIM_CALLS[0]["worst_case"] < Decimal("20.1")


def test_two_requests_each_write_a_charge_under_a_key_of_their_own(sponsored: tuple[TestClient, ModuleType]) -> None:
    client, probe = sponsored
    probe.STATE["grants"] = 2
    headers = _world(client)

    for _ in range(2):
        response, _ = _chat(client, headers)
        assert response.status_code == status.HTTP_200_OK, response.text

    keys = [charge["key"] for charge in probe.CHARGES]
    assert len(keys) == 2
    assert all(isinstance(key, str) and key for key in keys)
    assert len(set(keys)) == 2


@pytest.fixture
def two_offerings() -> Generator[Callable[[], None]]:
    """A function that publishes the catalog id, to be called once the test's writes are done.

    A price written after it would rebuild the index from the deployment's catalog and drop it.
    """

    try:
        yield _publish
    finally:
        reset_selector_index()


def _publish() -> None:
    offerings = ("openai:gpt-4o", "openai:gpt-4o-mini")
    rows = [OfferingRow(selector, "openai", "openai", 2.5) for selector in offerings]
    set_selector_index(build_selector_index(rows, {"acme/gpt-pair": ("acme/gpt-pair", offerings)}))


def _publish_offerings(*offerings: str) -> None:
    """The catalog id over ``offerings``, the first the cheapest, so a walk tries them in the order given."""
    rows = [
        OfferingRow(selector, selector.split(":", 1)[0], selector.split(":", 1)[0], 1.0 + position)
        for position, selector in enumerate(offerings)
    ]
    set_selector_index(build_selector_index(rows, {CATALOG_ID: (CATALOG_ID, offerings)}))


def _failing(*failing: str) -> AsyncMock:
    async def acompletion(**kwargs: Any) -> Any:
        if kwargs["model"] in failing:
            request = httpx.Request("POST", "http://upstream")
            raise httpx.HTTPStatusError("down", request=request, response=httpx.Response(503, request=request))
        return _completion(kwargs["model"].split(":", 1)[1])

    return AsyncMock(side_effect=acompletion)


def test_a_walk_over_two_offerings_claims_once_and_charges_the_one_that_served(
    sponsored: tuple[TestClient, ModuleType], two_offerings: Callable[[], None]
) -> None:
    client, probe = sponsored
    probe.STATE["model"] = CATALOG_ID
    headers = _world(client)
    # The head is cheaper than the offering the walk falls over to, and the claim is priced at the dearer.
    client.post(
        f"{API_ROOT}/pricing",
        json={"model_key": "openai:gpt-4o-mini", "input_price_per_million": 2000.0, "output_price_per_million": 2000.0},
        headers=MASTER,
    )
    two_offerings()

    response, upstream = _chat(client, headers, provider=_failing("openai:gpt-4o"))

    assert response.status_code == status.HTTP_200_OK, response.text
    assert [call.kwargs["model"] for call in upstream.call_args_list] == ["openai:gpt-4o", "openai:gpt-4o-mini"]
    assert all(call.kwargs["max_tokens"] == CAP for call in upstream.call_args_list)
    assert len(probe.CLAIM_CALLS) == 1
    assert probe.CLAIM_CALLS[0]["worst_case"] >= Decimal("40")
    (charge,) = probe.CHARGES
    assert charge["sponsored"] is True
    assert probe.RELEASES == []


def test_a_request_every_offering_fails_gives_the_grant_back_once(
    sponsored: tuple[TestClient, ModuleType], two_offerings: Callable[[], None]
) -> None:
    client, probe = sponsored
    probe.STATE["model"] = CATALOG_ID
    headers = _world(client)
    two_offerings()

    response, upstream = _chat(client, headers, provider=_failing("openai:gpt-4o", "openai:gpt-4o-mini"))

    assert response.status_code >= status.HTTP_500_INTERNAL_SERVER_ERROR, response.text
    assert len(upstream.call_args_list) == 2
    assert len(probe.CLAIMS) == 1
    assert len(probe.RELEASES) == 1
    assert probe.CHARGES == []
    assert probe.STATE["grants"] == 1


def test_a_single_offering_that_fails_gives_the_grant_back_and_a_served_one_does_not(
    sponsored: tuple[TestClient, ModuleType],
) -> None:
    client, probe = sponsored
    headers = _world(client)

    served, _ = _chat(client, headers)
    assert served.status_code == status.HTTP_200_OK, served.text
    assert probe.RELEASES == []
    probe.STATE["grants"] = 1

    failed, _ = _chat(client, headers, provider=_failing(FORCED))

    assert failed.status_code >= status.HTTP_500_INTERNAL_SERVER_ERROR, failed.text
    assert len(probe.RELEASES) == 1
    assert probe.STATE["grants"] == 1


def test_a_responses_request_the_provider_cannot_serve_claims_nothing(
    sponsored: tuple[TestClient, ModuleType],
) -> None:
    client, probe = sponsored
    headers = _world(client)

    with (
        patch("gateway.api.routes.responses.serves_responses", return_value=False),
        patch("gateway.api.routes.responses.aresponses", new=AsyncMock()) as upstream,
    ):
        response = client.post(f"{API_ROOT}/responses", json={"model": ASKED, "input": "hi"}, headers=headers)

    assert response.status_code == status.HTTP_400_BAD_REQUEST, response.text
    upstream.assert_not_awaited()
    assert probe.CLAIM_CALLS == []
    assert probe.STATE["grants"] == 1


def test_a_responses_request_a_guardrail_refuses_claims_nothing(sponsored: tuple[TestClient, ModuleType]) -> None:
    from gateway.services.guardrails import GuardrailResult, GuardrailVerdict

    client, probe = sponsored
    headers = _world(client)
    verdict = GuardrailVerdict(results=[GuardrailResult(profile="probe", mode="block", valid=False, score=0.99)])

    with (
        patch("gateway.api.routes._guardrails.run_input_guardrails", new=AsyncMock(return_value=verdict)),
        patch("gateway.api.routes.responses.aresponses", new=AsyncMock()) as upstream,
    ):
        response = client.post(
            f"{API_ROOT}/responses",
            json={"model": ASKED, "input": "hi", "guardrails": [{"profile": "probe"}]},
            headers=headers,
        )

    assert response.status_code == status.HTTP_403_FORBIDDEN, response.text
    upstream.assert_not_awaited()
    assert probe.CLAIM_CALLS == []
    assert probe.STATE["grants"] == 1


def test_a_model_the_caller_owns_the_endpoint_for_is_never_replaced_by_terms(
    sponsored: tuple[TestClient, ModuleType],
) -> None:
    client, probe = sponsored
    headers = _world(client)
    created = client.post(
        f"{API_ROOT}/provider-endpoints",
        json={"name": "my-vllm", "provider": "openai", "api_base": "https://1.1.1.1/v1", "user_id": "billed"},
        headers=MASTER,
    )
    assert created.status_code == status.HTTP_201_CREATED, created.text

    response, upstream = _chat(client, headers, model="my-vllm:qwen3")

    # The caller's own endpoint is served as it always was, and nothing is claimed for it.
    assert response.status_code == status.HTTP_200_OK, response.text
    assert upstream.call_args.kwargs["model"] == "openai:qwen3"
    assert "max_tokens" not in upstream.call_args.kwargs
    assert probe.CLAIM_CALLS == []
    assert probe.CHARGES == []


def test_an_unfunded_refusal_records_its_code_on_a_walk_and_on_a_tool_request(
    sponsored: tuple[TestClient, ModuleType],
    two_offerings: Callable[[], None],
    db_session_factory: Callable[[], Session],
) -> None:
    client, probe = sponsored
    probe.STATE["offer"] = False
    headers = _world(client)
    two_offerings()

    walked, _ = _chat(client, headers, model=CATALOG_ID)
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    plain, _ = _chat(client, headers, tools=tools)

    assert walked.status_code == plain.status_code == status.HTTP_402_PAYMENT_REQUIRED
    assert [(row.status_code, row.error_code) for row in _rows(db_session_factory)] == [
        (402, "insufficient_funds"),
        (402, "insufficient_funds"),
    ]


def test_a_playground_request_is_never_offered_terms(
    sponsored: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    """The Playground runs as a signed-in person, not a key, and never as a first request."""
    from gateway.models.tenancy import Organization, Workspace
    from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME

    from .test_playground import _identity

    client, probe = sponsored
    for model in (FORCED, ASKED):
        _price(client, model)
    assert client.get(f"{API_ROOT}/organizations/me", headers=MASTER).status_code == status.HTTP_200_OK
    with db_session_factory() as db:
        organization = Organization(name="Alpha", slug="alpha")
        db.add(organization)
        db.commit()
        db.refresh(organization)
        workspace = Workspace(name="Alpha one", organization_id=organization.id)
        db.add(workspace)
        db.commit()
        db.refresh(workspace)
        _, token = _identity(
            db, email="member@alpha.test", organization_id=organization.id, workspace_ids=(workspace.id,)
        )
        workspace_id = workspace.id

    upstream = AsyncMock(side_effect=lambda **kwargs: _completion(kwargs["model"].split(":", 1)[1]))
    client.cookies.set(SESSION_COOKIE_NAME, token)
    try:
        with patch("gateway.api.routes.chat.acompletion", new=upstream):
            response = client.post(
                f"{API_ROOT}/playground/chat/completions",
                json={"model": ASKED, "messages": _HI},
                params={"workspace_id": str(workspace_id)},
            )
    finally:
        client.cookies.clear()

    _assert_refused_as_unfunded(response, probe)
    upstream.assert_not_awaited()
    assert probe.OFFERED == []
    assert probe.CLAIM_CALLS == []
    assert probe.CHARGES == []


def _served_as_openai_eu(probe: ModuleType) -> None:
    """The port serves ``openai`` on a hosted instance of its own, which is the name a candidate is priced under."""
    probe.STATE["response_provider"] = "openai-eu"
    probe.STATE["implementation"] = "openai"


def test_a_walk_is_priced_at_the_names_it_is_served_under(
    sponsored: tuple[TestClient, ModuleType], two_offerings: Callable[[], None]
) -> None:
    client, probe = sponsored
    probe.STATE["model"] = CATALOG_ID
    probe.STATE["ceiling"] = Decimal("1")
    _served_as_openai_eu(probe)
    headers = _world(client)
    # Only the hosted names are dear: the names the candidates carry before the port serves them are cheap.
    for model, price in (("openai-eu:gpt-4o", 1.0), ("openai-eu:gpt-4o-mini", 2000.0)):
        priced = client.post(
            f"{API_ROOT}/pricing",
            json={"model_key": model, "input_price_per_million": price, "output_price_per_million": price},
            headers=MASTER,
        )
        assert priced.status_code == status.HTTP_200_OK, priced.text
    two_offerings()

    response, upstream = _chat(client, headers)

    _assert_refused_as_unfunded(response, probe)
    upstream.assert_not_awaited()
    assert probe.CLAIMS == []
    assert all(call["worst_case"] >= Decimal("40") for call in probe.CLAIM_CALLS)
    assert probe.STATE["grants"] == 1


def test_a_candidate_with_no_price_under_the_name_it_is_served_under_is_refused_not_counted_as_free(
    sponsored: tuple[TestClient, ModuleType],
) -> None:
    client, probe = sponsored
    _served_as_openai_eu(probe)
    headers = _world(client)

    response, upstream = _chat(client, headers)

    assert response.status_code == status.HTTP_402_PAYMENT_REQUIRED, response.text
    assert response.headers[ERROR_CODE_HEADER] == INSUFFICIENT_FUNDS
    upstream.assert_not_awaited()
    assert probe.CLAIM_CALLS == []
    assert probe.STATE["grants"] == 1


def test_a_walk_skips_a_head_the_deployment_does_not_pay_for_and_serves_the_next_on_the_claim(
    sponsored: tuple[TestClient, ModuleType],
) -> None:
    client, probe = sponsored
    probe.STATE["model"] = CATALOG_ID
    headers = _world(client)
    cheaper = client.post(
        f"{API_ROOT}/pricing",
        json={"model_key": "anthropic:claude-x", "input_price_per_million": 1.0, "output_price_per_million": 1.0},
        headers=MASTER,
    )
    assert cheaper.status_code == status.HTTP_200_OK, cheaper.text
    try:
        # The head is on the deployment's own configured key, which terms are never served on.
        _publish_offerings("anthropic:claude-x", "openai:gpt-4o")

        response, upstream = _chat(client, headers)

        assert response.status_code == status.HTTP_200_OK, response.text
        assert [call.kwargs["model"] for call in upstream.call_args_list] == ["openai:gpt-4o"]
        assert len(probe.CLAIMS) == 1
        (charge,) = probe.CHARGES
        assert charge["sponsored"] is True
    finally:
        reset_selector_index()


def test_a_walk_over_offerings_the_deployment_pays_for_none_of_is_refused_as_unfunded_and_claims_nothing(
    sponsored: tuple[TestClient, ModuleType],
) -> None:
    client, probe = sponsored
    probe.STATE["model"] = CATALOG_ID
    headers = _world(client)
    for model in ("anthropic:claude-x", "anthropic:claude-y"):
        _price(client, model)
    try:
        _publish_offerings("anthropic:claude-x", "anthropic:claude-y")

        response, upstream = _chat(client, headers)
    finally:
        reset_selector_index()

    assert response.status_code == status.HTTP_402_PAYMENT_REQUIRED, response.text
    assert response.headers[ERROR_CODE_HEADER] == INSUFFICIENT_FUNDS
    upstream.assert_not_awaited()
    assert probe.CLAIM_CALLS == []
    assert probe.CHARGES == []
    assert probe.STATE["grants"] == 1


def test_a_plan_the_key_leaves_one_offering_is_served_on_the_free_request_not_refused(
    sponsored: tuple[TestClient, ModuleType],
) -> None:
    client, probe = sponsored
    probe.STATE["model"] = CATALOG_ID
    headers = _world(client, allowed_models=[ASKED, FORCED])
    try:
        _publish_offerings(FORCED, "anthropic:claude-x")

        response, upstream = _chat(client, headers)

        assert response.status_code == status.HTTP_200_OK, response.text
        assert [call.kwargs["model"] for call in upstream.call_args_list] == [FORCED]
        assert len(probe.CLAIMS) == 1
        assert probe.GATES == []
        (charge,) = probe.CHARGES
        assert charge["sponsored"] is True
    finally:
        reset_selector_index()


def test_a_catalog_name_with_one_offering_is_served_on_the_terms_naming_it(
    sponsored: tuple[TestClient, ModuleType],
) -> None:
    client, probe = sponsored
    probe.STATE["model"] = "acme/gpt-solo"
    headers = _world(client)
    rows = [OfferingRow("openai:gpt-4o", "openai", "openai", 2.5)]
    set_selector_index(build_selector_index(rows, {"acme/gpt-solo": ("acme/gpt-solo", ("openai:gpt-4o",))}))
    try:
        response, upstream = _chat(client, headers)
    finally:
        reset_selector_index()

    assert response.status_code == status.HTTP_200_OK, response.text
    assert upstream.call_args.kwargs["model"] == "openai:gpt-4o"
    assert len(probe.CLAIMS) == 1
    (charge,) = probe.CHARGES
    assert charge["sponsored"] is True


def test_a_name_an_operator_alias_claims_is_not_a_catalog_name_and_is_refused_as_terms(
    sponsored: tuple[TestClient, ModuleType],
) -> None:
    client, probe = sponsored
    probe.STATE["model"] = "gptsolo"
    headers = _world(client)
    created = client.post(f"{API_ROOT}/aliases", json={"name": "gptsolo", "target": ASKED}, headers=MASTER)
    assert created.status_code == status.HTTP_200_OK, created.text
    rows = [OfferingRow("openai:gpt-4o", "openai", "openai", 2.5)]
    set_selector_index(build_selector_index(rows, {"gptsolo": ("gptsolo", ("openai:gpt-4o",))}))
    try:
        response, upstream = _chat(client, headers)
    finally:
        reset_selector_index()

    _assert_refused_as_unfunded(response, probe)
    upstream.assert_not_called()
    assert probe.CLAIMS == []


def test_a_refused_embeddings_request_is_recorded_as_unfunded(
    sponsored: tuple[TestClient, ModuleType], db_session_factory: Callable[[], Session]
) -> None:
    client, probe = sponsored
    probe.STATE["reason"] = "plan_stopped"
    headers = _world(client)
    _price(client, "openai:text-embedding-3-small")

    with patch("gateway.api.routes.embeddings.aembedding", new=AsyncMock()) as upstream:
        response = client.post(
            f"{API_ROOT}/embeddings", json={"model": "openai:text-embedding-3-small", "input": "hi"}, headers=headers
        )

    _assert_refused_as_unfunded(response, probe)
    upstream.assert_not_called()
    (row,) = _rows(db_session_factory)
    assert row.error_reason == response.headers["Otari-Error-Reason"] == "plan_stopped"
    assert (row.status, row.status_code, row.error_code) == ("error", 402, "insufficient_funds")


def _store_own_key(client: TestClient, provider: str) -> None:
    created = client.post(
        f"{API_ROOT}/organizations/me/provider-keys",
        json={"provider": provider, "name": "primary", "api_key": "sk-org-own-1234"},
        headers=MASTER,
    )
    assert created.status_code == status.HTTP_201_CREATED, created.text
    default = client.post(f"{API_ROOT}/organizations/me/provider-keys/{created.json()['id']}/default", headers=MASTER)
    assert default.status_code == status.HTTP_200_OK, default.text


@pytest.mark.parametrize("own", ["a stored key", "a configured key"])
def test_a_model_the_callers_own_credential_serves_is_served_on_it_unbilled_and_claims_nothing(
    sponsored: tuple[TestClient, ModuleType], own: str
) -> None:
    client, probe = sponsored
    headers = _world(client)
    asked = ASKED
    if own == "a stored key":
        _store_own_key(client, "openai")
    else:
        asked = "anthropic:claude-opus-4"
        _price(client, asked)

    response, upstream = _chat(client, headers, model=asked)

    assert response.status_code == status.HTTP_200_OK, response.text
    assert [call.kwargs["model"] for call in upstream.call_args_list] == [asked]
    assert "max_tokens" not in upstream.call_args.kwargs
    # The port is never shown a request its caller's own credential serves, and no funds gate runs for it.
    assert probe.OFFERED == []
    assert probe.CLAIM_CALLS == []
    assert probe.CHARGES == []
    assert probe.GATES == []
    assert probe.STATE["grants"] == 1


def test_a_model_the_gateway_cannot_resolve_is_not_offered_terms(sponsored: tuple[TestClient, ModuleType]) -> None:
    client, probe = sponsored
    headers = _world(client)

    response, upstream = _chat(client, headers, model="no-such-provider:gpt-4o")

    assert response.status_code == status.HTTP_400_BAD_REQUEST, response.text
    upstream.assert_not_awaited()
    assert probe.OFFERED == []
    assert probe.CLAIM_CALLS == []
    assert probe.STATE["grants"] == 1


def test_a_claim_that_does_not_commit_is_asked_for_again_by_the_next_candidate(
    sponsored: tuple[TestClient, ModuleType], two_offerings: Callable[[], None]
) -> None:
    from gateway.core.database import release_session

    client, probe = sponsored
    probe.STATE["model"] = CATALOG_ID
    headers = _world(client)
    two_offerings()
    commits = release_session
    failed: list[int] = []

    async def commit(session: Any) -> bool:
        if len(probe.CLAIM_CALLS) == 1 and not failed:
            # The claim's own commit: what the port wrote is rolled back with it.
            failed.append(1)
            await session.rollback()
            probe.CLAIMS.clear()
            probe.STATE["grants"] += 1
            return False
        return await commits(session)

    with patch("gateway.api.routes._pipeline.release_session", new=commit):
        response, upstream = _chat(client, headers)

    # The first candidate is skipped, and the second is served only on a claim of its own that landed.
    assert response.status_code == status.HTTP_200_OK, response.text
    assert [call.kwargs["model"] for call in upstream.call_args_list] == ["openai:gpt-4o-mini"]
    assert len(probe.CLAIM_CALLS) == 2
    assert len(probe.CLAIMS) == 1
    assert probe.RELEASES == []


def test_a_single_candidate_whose_claim_does_not_commit_is_refused_and_hands_nothing_back(
    sponsored: tuple[TestClient, ModuleType],
) -> None:
    client, probe = sponsored
    headers = _world(client)

    async def commit_fails(session: Any) -> bool:
        await session.rollback()
        return False

    with patch("gateway.api.routes._pipeline.release_session", new=commit_fails):
        response, upstream = _chat(client, headers)

    assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE, response.text
    upstream.assert_not_awaited()
    assert probe.RELEASES == []
    assert probe.CHARGES == []


def test_a_thinking_budget_the_cap_would_fall_under_is_dropped_and_the_request_is_served(
    sponsored: tuple[TestClient, ModuleType],
) -> None:
    client, probe = sponsored
    probe.STATE["max_output_tokens"] = 1024
    headers = _world(client)
    seen: dict[str, Any] = {}

    async def amessages(kwargs: dict[str, Any], **_: Any) -> Any:
        seen.update(kwargs)
        return _text_response()

    with patch("gateway.services.inference._messages_responses_bridge.amessages_via_responses", new=amessages):
        response = client.post(
            f"{API_ROOT}/messages",
            json={
                "model": ASKED,
                "max_tokens": 8000,
                "thinking": {"type": "enabled", "budget_tokens": 4096},
                "messages": _HI,
            },
            headers=headers,
        )

    assert response.status_code == status.HTTP_200_OK, response.text
    assert seen["max_tokens"] == 1024
    assert "thinking" not in seen
    assert len(probe.CLAIMS) == 1


def test_a_model_no_credential_serves_is_not_rebound_to_the_terms(sponsored: tuple[TestClient, ModuleType]) -> None:
    client, probe = sponsored
    headers = _world(client)
    _price(client, "groq:llama-3.3-70b")

    response, upstream = _chat(client, headers, model="groq:llama-3.3-70b")

    # The fleet serves openai and nothing else, so the request meets what it always met.
    assert response.status_code == status.HTTP_424_FAILED_DEPENDENCY, response.text
    upstream.assert_not_awaited()
    assert probe.CLAIM_CALLS == []
    assert probe.STATE["grants"] == 1
