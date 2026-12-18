from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from langchain_otari import ChatOtari
from openai import PermissionDeniedError

pytest.importorskip("langchain", minversion="1.3.0")
from langchain.agents import create_agent
from langchain_otari.middleware import (
    OtariBudgetExceeded,
    OtariContext,
    OtariGuardrailViolation,
    OtariMiddleware,
    OtariModerationBlocked,
    OtariModerationMiddleware,
)
from langgraph.checkpoint.memory import InMemorySaver


@pytest.fixture(params=[False, True], ids=["sync", "async"])
def invoke(request):
    def run(
        respond,
        *,
        tools=None,
        moderate=False,
        standalone=False,
        authorize=lambda *_: True,
        context=OtariContext(user="alice"),
        content="hello",
        **kwargs,
    ):
        async def exercise():
            transport = httpx.MockTransport(respond)
            async with httpx.AsyncClient(transport=transport) as async_client:
                with httpx.Client(transport=transport) as client:
                    model = ChatOtari(
                        model="alias",
                        base_url="https://gateway.test/api/v1",
                        api_key="key",
                        http_client=client,
                        http_async_client=async_client,
                        max_retries=0,
                        **kwargs,
                    )
                    middleware = [] if standalone else [OtariMiddleware()]
                    if moderate:
                        middleware.append(
                            OtariModerationMiddleware(model="openai:omni-moderation-latest", authorize=authorize)
                        )
                    agent = create_agent(model, tools=tools, middleware=middleware, context_schema=OtariContext)
                    state = {"messages": [{"role": "user", "content": "earlier"}, {"role": "user", "content": content}]}
                    config = {"metadata": {"user": "untrusted", "conversation_id": "private"}, "tags": ["private"]}
                    if request.param:
                        return await agent.ainvoke(state, context=context, config=config)
                    return agent.invoke(state, context=context, config=config)

        return asyncio.run(exercise())

    return run


def test_context_and_moderation(invoke):
    paths = []

    def lookup() -> str:
        """Look up the answer."""
        return "answer"

    def respond(request):
        paths.append(request.url.path)
        assert request.url.host == "gateway.test"
        assert request.headers["authorization"] == "Bearer key"
        body = json.loads(request.content)
        assert "private" not in str(body) + str(request.headers)
        assert request.headers["Otari-End-User-Budget"] == "selected"
        if request.url.path.endswith("/moderations"):
            assert "Other" not in request.headers
            assert "Otari-Region" not in request.headers
            assert body == {"model": "openai:omni-moderation-latest", "user": "alice", "input": ["earlier", "hello"]}
            return httpx.Response(200, json={"results": [{"flagged": False}, {"flagged": False}]})
        assert body["user"] == "alice"
        assert body["model"] == "alias"
        assert request.headers["Otari-Conversation-Id"] == "run"
        assert request.headers["Otari-Tags"] == "team=a%2Cb"
        assert request.headers["Otari-Region"] == "eu"
        assert request.headers["Otari-Router"] == "off"
        assert request.headers["Other"] == "kept"
        if len(paths) == 2:
            call = {"id": "call-1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
            choice = {
                "message": {"role": "assistant", "content": None, "tool_calls": [call]},
                "index": 0,
                "finish_reason": "tool_calls",
            }
            return httpx.Response(200, json={"id": "lookup", "model": "alias", "choices": [choice]})
        assert body["messages"][-1]["role"] == "tool"
        choice = {"message": {"role": "assistant", "content": "ok"}, "index": 0, "finish_reason": "stop"}
        return httpx.Response(200, json={"id": "answer", "model": "alias", "choices": [choice]})

    context = OtariContext(user="alice", conversation_id="run", otari_tags={"team": "a,b"}, region="eu", router="off")
    result = invoke(
        respond,
        tools=[lookup],
        moderate=True,
        context=context,
        model_kwargs={"extra_headers": {"Other": "kept", "otari-region": "us", "otari-end-user-budget": "selected"}},
    )
    assert result["messages"][-1].content == "ok"
    assert paths == ["/api/v1/moderations", "/api/v1/chat/completions"] * 2


@pytest.mark.parametrize(
    ("results", "error"),
    [
        ([{"flagged": True}, {"flagged": False}], OtariModerationBlocked),
        ([{"flagged": False}], ValueError),
        ([{"flagged": False}, {"flagged": "false"}], ValueError),
        ([], ValueError),
        (None, ValueError),
    ],
)
def test_no_chat_without_clear_moderation(invoke, results, error):
    def respond(request):
        assert request.url.path.endswith("/moderations")
        return httpx.Response(200, json={"results": results})

    with pytest.raises(error):
        invoke(respond, moderate=True)


@pytest.mark.parametrize(
    ("code", "error"),
    [
        ("budget_exceeded", OtariBudgetExceeded),
        ("guardrail_violation", OtariGuardrailViolation),
        ("user_mismatch", PermissionDeniedError),
        ("model_not_allowed", PermissionDeniedError),
    ],
)
@pytest.mark.parametrize("moderate", [True, False])
def test_refusals(invoke, code, error, moderate):
    paths = []

    def respond(request):
        paths.append(request.url.path)
        return httpx.Response(
            403,
            headers={"Otari-Error-Code": code, "Otari-Budget-Scope": "user", "Retry-After": "60"},
            json={"error": {"message": "denied"}},
        )

    with pytest.raises(error) as caught:
        invoke(respond, moderate=moderate)
    assert paths == ["/api/v1/moderations" if moderate else "/api/v1/chat/completions"]
    if code == "budget_exceeded":
        assert caught.value.scope == "user"
        assert caught.value.retry_after == "60"


def test_invalid_context_or_content_stops_before_network(invoke):
    def unexpected(request):
        pytest.fail("unexpected network call")

    with pytest.raises(TypeError, match="OtariContext"):
        invoke(unexpected, context=None)
    with pytest.raises(ValueError, match="plain-text"):
        invoke(unexpected, moderate=True, content=[{"type": "text", "text": "hello"}])
    with pytest.raises(ValueError, match="conflicts"):
        invoke(unexpected, extra_body={"user": "other"})
    with pytest.raises(ValueError, match="conflicts"):
        invoke(
            unexpected,
            context=OtariContext(otari_tags={"team": "one"}),
            extra_body={"metadata": {"spend_logs_metadata": {"team": "two"}}},
        )

    with pytest.raises(ValueError, match="default header"):
        invoke(unexpected, context=OtariContext(region="eu"), default_headers={"otari-region": "us"})


def test_replace_blocked_message_in_checkpoint():
    def respond(request):
        body = json.loads(request.content)
        if request.url.path.endswith("/moderations"):
            assert "user" not in body
            return httpx.Response(200, json={"results": [{"flagged": text == "blocked"} for text in body["input"]]})
        assert [message["content"] for message in body["messages"]] == ["replacement"]
        choice = {"message": {"role": "assistant", "content": "ok"}, "index": 0, "finish_reason": "stop"}
        return httpx.Response(200, json={"id": "answer", "model": "alias", "choices": [choice]})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        model = ChatOtari(model="alias", api_key="key", http_client=client)
        agent = create_agent(
            model,
            middleware=[OtariModerationMiddleware(model="moderation", authorize=lambda *_: True)],
            checkpointer=InMemorySaver(),
        )
        config = {"configurable": {"thread_id": "thread"}}
        with pytest.raises(OtariModerationBlocked):
            agent.invoke({"messages": [{"role": "user", "id": "turn", "content": "blocked"}]}, config)
        result = agent.invoke({"messages": [{"role": "user", "id": "turn", "content": "replacement"}]}, config)
        assert result["messages"][-1].content == "ok"


def test_empty_context_tags_remove_raw_headers(invoke):
    def respond(request):
        assert "Otari-Tags" not in request.headers
        assert request.headers["Other"] == "kept"
        choice = {"message": {"role": "assistant", "content": "ok"}, "index": 0, "finish_reason": "stop"}
        return httpx.Response(200, json={"id": "answer", "model": "alias", "choices": [choice]})

    invoke(
        respond,
        context=OtariContext(otari_tags={}),
        model_kwargs={"extra_headers": {"oTaRi-TaGs": "team=old", "Other": "kept"}},
    )


@pytest.mark.parametrize("decision", [False, None, 1])
def test_moderation_requires_explicit_disclosure_approval(invoke, decision):
    def unexpected(request):
        pytest.fail("unexpected network call")

    def policy(model, texts, context):
        assert model == "openai:omni-moderation-latest"
        assert texts == ("earlier", "hello")
        assert context.user == "alice"
        return decision

    with pytest.raises(OtariModerationBlocked, match="disclosure"):
        invoke(unexpected, moderate=True, authorize=policy)


def test_conflicting_budget_stops_before_moderation(invoke):
    with pytest.raises(ValueError, match="budget headers"):
        invoke(
            lambda *_: pytest.fail("unexpected network call"),
            moderate=True,
            default_headers={"Otari-End-User-Budget": "first"},
            model_kwargs={"extra_headers": {"otari-end-user-budget": "second"}},
        )


@pytest.mark.parametrize(
    ("context", "extra_body", "expected"),
    [
        (OtariContext(), None, "default-user"),
        (OtariContext(user="trusted"), None, "trusted"),
        (OtariContext(), {"user": "body-user"}, "body-user"),
    ],
)
@pytest.mark.parametrize("standalone", [True, False])
def test_moderation_uses_chat_billing_identity(invoke, context, extra_body, expected, standalone):
    paths = []

    def respond(request):
        paths.append(request.url.path)
        assert json.loads(request.content)["user"] == expected
        assert request.headers["Otari-End-User-Budget"] == "selected"
        if request.url.path.endswith("/moderations"):
            return httpx.Response(200, json={"results": [{"flagged": False}, {"flagged": False}]})
        choice = {"message": {"role": "assistant", "content": "ok"}, "index": 0, "finish_reason": "stop"}
        return httpx.Response(200, json={"id": "answer", "model": "alias", "choices": [choice]})

    invoke(
        respond,
        context=context,
        moderate=True,
        extra_body=extra_body,
        standalone=standalone,
        model_kwargs={"user": "default-user", "extra_headers": {"Otari-End-User-Budget": "selected"}},
    )
    assert paths == ["/api/v1/moderations", "/api/v1/chat/completions"]


def test_chat_budget_exhausted_after_successful_moderation(invoke):
    paths = []

    def respond(request):
        paths.append(request.url.path)
        if request.url.path.endswith("/moderations"):
            return httpx.Response(200, json={"results": [{"flagged": False}, {"flagged": False}]})
        return httpx.Response(
            403,
            headers={"Otari-Error-Code": "budget_exceeded", "Otari-Budget-Scope": "user"},
            json={"error": {"message": "denied"}},
        )

    with pytest.raises(OtariBudgetExceeded) as caught:
        invoke(respond, moderate=True)
    assert caught.value.scope == "user"
    assert paths == ["/api/v1/moderations", "/api/v1/chat/completions"]
