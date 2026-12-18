from __future__ import annotations

import asyncio
import json
from decimal import Decimal

import httpx
import pytest
from langchain_core.load import dumps, loads
from langchain_otari import ChatOtari, OtariUsageCallbackHandler

ROUTE = {"request_id": "req-42", "provider": "openai", "model": "backup", "attempt_count": 2, "fallback": True}
COST = {"cost_usd": "0.001234", "tool_cost_usd": "0.000000", "pricing_source": "defaults"}


@pytest.mark.parametrize("finish_usage", [False, True])
def test_chat_metadata(finish_usage: bool) -> None:
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        body = json.loads(request.content)
        assert not {"otari_tags", "conversation_id", "metadata", "tags"} & body.keys()
        assert "private" not in str(request.headers) + str(body)
        headers = {
            "Otari-Provider": "openai",
            "Otari-Model": "backup",
            "Otari-Attempt-Count": "2",
            "Otari-Fallback": "true",
            "Otari-Request-ID": "req-42",
            "Otari-Unknown": "hidden",
            "Set-Cookie": "hidden",
        }
        base = {"id": "chatcmpl-1", "model": "alias", "created": 1}
        usage = {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3, **COST}
        message = {"role": "assistant", "content": "ok"}
        if "response_format" in body:
            message["content"] = '{"answer":"ok"}'
        if body["stream"]:
            assert body["stream_options"] == {"include_usage": True}
            chunks = [
                {"choices": [{"index": 0, "delta": message, "finish_reason": None}]},
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            ]
            if not finish_usage:
                chunks.append({"choices": []})
            chunks[-1]["usage"] = usage
            events = "".join(
                f"data: {json.dumps({**base, 'object': 'chat.completion.chunk', **c})}\n\n" for c in chunks
            )
            headers["content-type"] = "text/event-stream"
            return httpx.Response(200, headers=headers, text=events + "data: [DONE]\n\n")
        choice = {"message": message, "index": 0, "finish_reason": "stop"}
        return httpx.Response(
            200, headers=headers, json={**base, "object": "chat.completion", "choices": [choice], "usage": usage}
        )

    async def exercise() -> None:
        transport = httpx.MockTransport(respond)
        async with httpx.AsyncClient(transport=transport) as async_client:
            with httpx.Client(transport=transport) as client:
                model = ChatOtari(
                    model="alias",
                    api_key="key",
                    http_client=client,
                    http_async_client=async_client,
                    conversation_id="default",
                    otari_tags={"team": "docs"},
                    metadata={"key": "private"},
                    tags=["private"],
                )
                usage = OtariUsageCallbackHandler()
                options = {
                    "config": {"callbacks": [usage], "metadata": {"secret": "private"}, "tags": ["private"]},
                    "conversation_id": "run-42",
                    "otari_tags": {"a,=": " café%+\r\n"},
                    "extra_headers": {"Other": "kept", "otari-tags": "stale=value"},
                }
                replies = [model.invoke("hi", **options), await model.ainvoke("hi", **options)]
                for chunks in (list(model.stream("hi", **options)), [c async for c in model.astream("hi", **options)]):
                    assert chunks[0].response_metadata["otari"] == ROUTE
                    assert next(c for c in chunks if c.usage_metadata).response_metadata["otari"] == COST
                    replies.append(chunks[0] + chunks[1:])
                replies.append(model.model_copy(update={"streaming": True}).invoke("hi", **options))
                assert usage.calls == usage.fallbacks == 5
                assert usage.providers == {"openai": 5}
                assert usage.total_cost_usd == 5 * Decimal(COST["cost_usd"])
                assert usage.missing_costs == 0
                for reply in replies:
                    assert reply.content == "ok"
                    assert reply.response_metadata["otari"] == {**ROUTE, **COST}
                    assert reply.usage_metadata["total_tokens"] == 3
                    assert "hidden" not in str(reply)
                schema = {"type": "json_schema", "json_schema": {"name": "Answer", "schema": {"type": "object"}}}
                for chunks in (
                    list(model.stream("hi", response_format=schema, **options)),
                    [c async for c in model.astream("hi", response_format=schema, **options)],
                ):
                    assert (chunks[0] + chunks[1:]).response_metadata["otari"] == COST
                for request in requests:
                    assert request.headers["otari-conversation-id"] == "run-42"
                    assert request.headers["otari-tags"] == "a%2C%3D=%20caf%C3%A9%25%2B%0D%0A"
                    assert request.headers["other"] == "kept"
                model.invoke("hi")
                assert requests[-1].headers["otari-conversation-id"] == "default"
                assert requests[-1].headers["otari-tags"] == "team=docs"
                model.invoke("hi", conversation_id="x" * 512)
                assert requests[-1].headers["otari-conversation-id"] == "x" * 512
                model.invoke("hi", conversation_id=None, otari_tags={})
                assert "otari-tags" not in requests[-1].headers
                assert "otari-conversation-id" not in requests[-1].headers

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "options",
    [
        {"conversation_id": "run\r\nInjected: yes"},
        {"conversation_id": " "},
        {"conversation_id": "x" * 513},
        {"conversation_id": "é"},
        {"otari_tags": {"session_id": "shared"}},
        {"otari_tags": {"": "x"}},
        {"otari_tags": {"x": 1}},
        {"otari_tags": {"y" * 65: "x"}},
        {"otari_tags": {"y": "x" * 513}},
        {"otari_tags": {str(i): "x" for i in range(17)}},
    ],
)
def test_invalid_options(options: dict) -> None:
    with pytest.raises(ValueError):
        ChatOtari(model="alias", api_key="test", **options)
    with pytest.raises(ValueError):
        ChatOtari(model="alias", api_key="test").invoke("hi", **options)


def test_session_round_trip() -> None:
    model = ChatOtari(model="alias", api_key="original", conversation_id="run", otari_tags={"node": "lookup"})
    serialized = dumps(model)
    assert "original" not in serialized
    restored = loads(
        serialized,
        allowed_objects=[ChatOtari],
        valid_namespaces=["langchain_otari"],
        secrets_map={"OTARI_API_KEY": "replacement"},
        secrets_from_env=False,
    )
    assert restored.root_client.api_key == "replacement"
    assert restored.conversation_id == "run"
    assert restored.otari_tags == {"node": "lookup"}


@pytest.mark.parametrize("keep_headers", [False, True])
@pytest.mark.parametrize("cost", [None, "0.000000"])
def test_unknown_and_free_costs(keep_headers: bool, cost: str | None) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.headers["otari-tags"] == "team=legacy"
        usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, "cost_usd": cost}
        return httpx.Response(
            200,
            headers={"Otari-Fallback": "false", "Otari-Attempt-Count": "invalid", "Other": "header"},
            json={
                "id": "chatcmpl-1",
                "model": "alias",
                "created": 1,
                "object": "chat.completion",
                "choices": [{"message": {"role": "assistant", "content": "ok"}, "index": 0, "finish_reason": "stop"}],
                "usage": usage,
            },
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        model = ChatOtari(
            model="alias",
            api_key="test",
            http_client=client,
            default_headers={"Otari-Tags": "team=legacy"},
            include_response_headers=keep_headers,
        )
        metadata = model.invoke("hi").response_metadata
        assert metadata["otari"] == ({"fallback": False, "cost_usd": cost} if cost else {"fallback": False})
        assert ("headers" in metadata) == keep_headers


@pytest.mark.filterwarnings("error:Cannot currently include response headers")
def test_structured_stream_does_not_request_raw_headers() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["response_format"]["type"] == "json_schema"
        return httpx.Response(400, json={"error": {"message": "unsupported schema"}})

    from openai import BadRequestError

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        model = ChatOtari(model="alias", api_key="test", http_client=client)
        schema = {"title": "Answer", "type": "object", "properties": {"text": {"type": "string"}}}
        structured = model.with_structured_output(schema, method="json_schema")
        with pytest.raises(BadRequestError):
            list(structured.stream("hi"))


def test_combined_spend_tag_limit() -> None:
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}]})

    metadata = {str(i): "value" for i in range(16)}
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        model = ChatOtari(model="alias", api_key="test", http_client=client, otari_tags={"team": "docs"})
        with pytest.raises(ValueError, match="16 distinct tags"):
            model.invoke("hi", extra_body={"metadata": metadata})
        with pytest.raises(ValueError, match="16 distinct tags"):
            model.invoke("hi", extra_body={"metadata": {"spend_logs_metadata": metadata}})
        assert not requests

        model.invoke("hi", extra_body={"metadata": metadata}, otari_tags={"0": "overlap"})
        assert json.loads(requests[-1].content)["metadata"] == metadata
        assert requests[-1].headers["otari-tags"] == "0=overlap"

        body = {**metadata, "0": None, "spend_logs_metadata": {"1": "override"}}
        model.invoke("hi", extra_body={"metadata": body})
        assert json.loads(requests[-1].content)["metadata"] == body
        assert requests[-1].headers["otari-tags"] == "team=docs"
