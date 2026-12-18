"""Tests for the /api/v1/responses gateway endpoint."""

import json
from typing import Any, AsyncIterator
from unittest.mock import AsyncMock, patch

import pytest
from any_llm.types.responses import Response
from fastapi.testclient import TestClient
from openai.types.responses import ResponseCompletedEvent, ResponseCreatedEvent

from gateway.core.config import API_KEY_HEADER, API_ROOT


class _FakeUsage:
    def __init__(self, input_tokens: int, output_tokens: int, total_tokens: int | None = None) -> None:
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.total_tokens = total_tokens or input_tokens + output_tokens


class _FakeResponse:
    def __init__(self, payload: dict[str, Any], usage: _FakeUsage | None = None) -> None:
        self._payload = payload
        self.usage = usage

    def model_dump(self, *, exclude_none: bool = False, by_alias: bool = False) -> dict[str, Any]:
        return self._payload


class _FakeStreamEvent:
    def __init__(self, event_type: str, payload: dict[str, Any], response: _FakeResponse | None = None) -> None:
        self.type = event_type
        self._payload = payload
        self.response = response

    def model_dump_json(self, *, exclude_none: bool = False, by_alias: bool = False) -> str:
        return json.dumps(self._payload)


def _make_stream(events: list[_FakeStreamEvent]) -> AsyncIterator[_FakeStreamEvent]:
    async def _generator() -> AsyncIterator[_FakeStreamEvent]:
        for event in events:
            yield event

    return _generator()


def _make_failing_stream(
    events: list[_FakeStreamEvent],
    exc: Exception,
) -> AsyncIterator[_FakeStreamEvent]:
    async def _generator() -> AsyncIterator[_FakeStreamEvent]:
        for event in events:
            yield event
        raise exc

    return _generator()


def test_responses_endpoint_basic_completion(
    client: TestClient,
    master_key_header: dict[str, str],
    responses_request_body: dict[str, Any],
) -> None:
    """Test basic non-streaming Responses call."""

    fake_usage = _FakeUsage(input_tokens=10, output_tokens=20)
    fake_payload = {"id": "resp_123", "output": [{"type": "message", "content": "Hello"}]}

    with patch(
        "gateway.api.routes.responses.aresponses",
        new_callable=AsyncMock,
        return_value=_FakeResponse(fake_payload, fake_usage),
    ):
        result = client.post(f"{API_ROOT}/responses", json=responses_request_body, headers=master_key_header)

    assert result.status_code == 200
    data = result.json()
    assert data["id"] == "resp_123"
    assert data["output"][0]["content"] == "Hello"


@pytest.mark.parametrize("stream", [False, True])
def test_a_background_response_is_refused_before_any_provider_is_called(
    client: TestClient,
    master_key_header: dict[str, str],
    responses_request_body: dict[str, Any],
    stream: bool,
) -> None:
    """A queued response reports no usage and is billed upstream later, which nothing here would see."""
    body = {**responses_request_body, "background": True, "stream": stream}
    with patch("gateway.api.routes.responses.aresponses", new_callable=AsyncMock) as provider:
        result = client.post(f"{API_ROOT}/responses", json=body, headers=master_key_header)

    assert result.status_code == 400, result.text
    assert "background is not supported" in result.text
    provider.assert_not_called()


def test_a_response_with_background_off_is_served(
    client: TestClient,
    master_key_header: dict[str, str],
    responses_request_body: dict[str, Any],
) -> None:
    payload = {"id": "resp_fg", "output": [{"type": "message", "content": "Hello"}]}
    with patch(
        "gateway.api.routes.responses.aresponses",
        new_callable=AsyncMock,
        return_value=_FakeResponse(payload, _FakeUsage(input_tokens=1, output_tokens=1)),
    ):
        result = client.post(
            f"{API_ROOT}/responses", json={**responses_request_body, "background": False}, headers=master_key_header
        )

    assert result.status_code == 200, result.text


def test_responses_endpoint_scopes_prompt_cache_key(
    client: TestClient,
    master_key_header: dict[str, str],
    responses_request_body: dict[str, Any],
) -> None:
    """The Responses API binds provider cache routing to the billed user."""
    responses_request_body["prompt_cache_key"] = "tenant-session-123"
    mock_aresponses = AsyncMock(return_value=_FakeResponse({"id": "resp_123", "output": []}))

    with patch("gateway.api.routes.responses.aresponses", new=mock_aresponses):
        result = client.post(f"{API_ROOT}/responses", json=responses_request_body, headers=master_key_header)

    assert result.status_code == 200
    assert mock_aresponses.await_args is not None
    scoped_cache_key = mock_aresponses.await_args.kwargs["prompt_cache_key"]
    assert scoped_cache_key != "tenant-session-123"
    assert len(scoped_cache_key) == 64


@pytest.mark.parametrize("stream", [False, True])
def test_responses_endpoint_does_not_send_the_user_upstream(
    client: TestClient,
    master_key_header: dict[str, str],
    responses_request_body: dict[str, Any],
    stream: bool,
) -> None:
    """The billed user stays the gateway's, as on Chat Completions, so a provider refusing ``user`` still serves."""
    responses_request_body["stream"] = stream
    usage = _FakeUsage(5, 7)
    completed = _FakeStreamEvent("response.completed", {"event": "completed"}, response=_FakeResponse({}, usage))
    reply: Any = _make_stream([completed]) if stream else _FakeResponse({"id": "resp_123", "output": []}, usage)
    mock_aresponses = AsyncMock(return_value=reply)

    with patch("gateway.api.routes.responses.aresponses", new=mock_aresponses):
        result = client.post(f"{API_ROOT}/responses", json=responses_request_body, headers=master_key_header)

    assert result.status_code == 200, result.text
    if stream:
        assert "event: response.completed" in result.text
        assert '"error"' not in result.text
    assert mock_aresponses.await_args is not None
    assert "user" not in mock_aresponses.await_args.kwargs


def test_responses_endpoint_master_key_requires_user(
    client: TestClient,
    master_key_header: dict[str, str],
    responses_request_body: dict[str, Any],
) -> None:
    """Master key authentication requires explicit user field."""

    responses_request_body.pop("user")

    with patch("gateway.api.routes.responses.aresponses", new_callable=AsyncMock) as mock_call:
        result = client.post(f"{API_ROOT}/responses", json=responses_request_body, headers=master_key_header)

    assert result.status_code == 400
    assert result.json()["detail"] == "When using master key, 'user' field is required in request body"
    mock_call.assert_not_called()


def test_responses_endpoint_rejects_unsupported_provider(
    client: TestClient,
    master_key_header: dict[str, str],
    responses_request_body: dict[str, Any],
) -> None:
    """Requests to providers that support neither Responses nor chat completions are rejected."""

    responses_request_body["model"] = "anthropic:claude-3-5"

    class _UnsupportedProvider:
        SUPPORTS_RESPONSES = False
        SUPPORTS_COMPLETION = False

    with (
        patch("gateway.api.routes.responses.aresponses", new_callable=AsyncMock) as mock_call,
        patch("any_llm.AnyLLM.get_provider_class", return_value=_UnsupportedProvider),
    ):
        result = client.post(f"{API_ROOT}/responses", json=responses_request_body, headers=master_key_header)

    assert result.status_code == 400
    assert "does not support" in result.json()["detail"]
    mock_call.assert_not_called()


def test_responses_endpoint_streaming(
    client: TestClient,
    master_key_header: dict[str, str],
    responses_request_body: dict[str, Any],
) -> None:
    """Streaming responses emit SSE events and done marker."""

    responses_request_body["stream"] = True
    events = [
        _FakeStreamEvent("response.created", {"event": "created"}),
        _FakeStreamEvent(
            "response.completed",
            {"event": "completed"},
            response=_FakeResponse({}, usage=_FakeUsage(5, 7)),
        ),
    ]

    with patch("gateway.api.routes.responses.aresponses", new_callable=AsyncMock, return_value=_make_stream(events)):
        resp = client.post(f"{API_ROOT}/responses", json=responses_request_body, headers=master_key_header)

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    lines = list(resp.iter_lines())

    assert "event: response.created" in lines
    assert "event: response.completed" in lines
    data_lines = [line for line in lines if line.startswith("data: ") and line != "data: [DONE]"]
    assert data_lines, "Expected at least one payload data line"
    json.loads(data_lines[0][6:])
    assert "data: [DONE]" in lines


def test_responses_endpoint_preserves_encrypted_reasoning_fields(
    client: TestClient,
    master_key_header: dict[str, str],
    responses_request_body: dict[str, Any],
) -> None:
    """Ensure reasoning fields pass through untouched."""

    responses_request_body.update(
        {
            "reasoning": {"effort": "medium"},
            "include": ["reasoning.encrypted_content"],
        }
    )

    payload = {"id": "resp_reasoning", "reasoning": {"encrypted_content": "***"}}

    with patch(
        "gateway.api.routes.responses.aresponses", new_callable=AsyncMock, return_value=_FakeResponse(payload)
    ) as mock_call:
        result = client.post(f"{API_ROOT}/responses", json=responses_request_body, headers=master_key_header)

    assert result.status_code == 200
    assert result.json()["reasoning"]["encrypted_content"] == "***"

    assert mock_call.await_args is not None
    kwargs = mock_call.await_args.kwargs
    assert kwargs["include"] == ["reasoning.encrypted_content"]
    assert kwargs["reasoning"] == {"effort": "medium"}


def test_responses_endpoint_bearer_auth(
    client: TestClient,
    api_key_obj: dict[str, Any],
    responses_request_body: dict[str, Any],
) -> None:
    """Standard Bearer auth header is accepted."""

    headers = {API_KEY_HEADER: f"Bearer {api_key_obj['key']}"}

    body = {k: v for k, v in responses_request_body.items() if k != "user"}

    with patch(
        "gateway.api.routes.responses.aresponses",
        new_callable=AsyncMock,
        return_value=_FakeResponse({"id": "resp_token"}),
    ):
        result = client.post(f"{API_ROOT}/responses", json=body, headers=headers)

    assert result.status_code == 200
    assert result.json()["id"] == "resp_token"


def test_responses_endpoint_provider_error_non_streaming(
    client: TestClient,
    master_key_header: dict[str, str],
    responses_request_body: dict[str, Any],
) -> None:
    """Provider failures bubble up as HTTP 502 errors."""

    with patch(
        "gateway.api.routes.responses.aresponses",
        new_callable=AsyncMock,
        side_effect=RuntimeError("boom"),
    ):
        result = client.post(f"{API_ROOT}/responses", json=responses_request_body, headers=master_key_header)

    assert result.status_code == 502
    assert result.json() == {
        "detail": "LLM provider error",
        "error": {"message": "LLM provider error", "type": "api_error", "detail": "LLM provider error"},
    }


def test_responses_endpoint_provider_error_streaming(
    client: TestClient,
    master_key_header: dict[str, str],
    responses_request_body: dict[str, Any],
) -> None:
    """Provider errors before the stream starts return HTTP error."""

    responses_request_body["stream"] = True

    with patch(
        "gateway.api.routes.responses.aresponses",
        new_callable=AsyncMock,
        side_effect=RuntimeError("boom"),
    ):
        result = client.post(f"{API_ROOT}/responses", json=responses_request_body, headers=master_key_header)

    assert result.status_code == 502
    assert result.json() == {
        "detail": "LLM provider error",
        "error": {"message": "LLM provider error", "type": "api_error", "detail": "LLM provider error"},
    }


def test_responses_endpoint_no_usage_data(
    client: TestClient,
    master_key_header: dict[str, str],
    responses_request_body: dict[str, Any],
) -> None:
    """Responses without usage data still succeed."""

    payload = {"id": "resp_no_usage", "output": []}

    with patch(
        "gateway.api.routes.responses.aresponses",
        new_callable=AsyncMock,
        return_value=_FakeResponse(payload, usage=None),
    ):
        result = client.post(f"{API_ROOT}/responses", json=responses_request_body, headers=master_key_header)

    assert result.status_code == 200
    assert result.json()["id"] == "resp_no_usage"


_JSON_SCHEMA_FORMAT = {
    "type": "json_schema",
    "name": "answer",
    "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]},
    "strict": True,
}


def _structured_response(status: str = "completed") -> Response:
    """A Responses object echoing the JSON schema it was asked for, as OpenAI and Groq answer."""
    return Response.model_validate(
        {
            "id": "resp_json",
            "object": "response",
            "created_at": 1700000000,
            "model": "gpt-4.1",
            "status": status,
            "output": [],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "text": {"format": _JSON_SCHEMA_FORMAT},
            "usage": {
                "input_tokens": 5,
                "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                "output_tokens": 7,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": 12,
            },
        }
    )


@pytest.mark.parametrize("stream", [False, True], ids=["unstreamed", "streamed"])
def test_responses_endpoint_returns_the_json_schema_under_its_wire_name(
    client: TestClient,
    master_key_header: dict[str, str],
    responses_request_body: dict[str, Any],
    stream: bool,
) -> None:
    """``text.format.schema`` is ``schema_`` in Python, and a client reading ``schema_`` finds no schema."""
    responses_request_body.update({"stream": stream, "text": {"format": _JSON_SCHEMA_FORMAT}})

    async def _events() -> AsyncIterator[ResponseCreatedEvent | ResponseCompletedEvent]:
        yield ResponseCreatedEvent(
            type="response.created", sequence_number=0, response=_structured_response("in_progress")
        )
        yield ResponseCompletedEvent(type="response.completed", sequence_number=1, response=_structured_response())

    reply: Any = _events() if stream else _structured_response()

    with patch("gateway.api.routes.responses.aresponses", new_callable=AsyncMock, return_value=reply):
        result = client.post(f"{API_ROOT}/responses", json=responses_request_body, headers=master_key_header)

    assert result.status_code == 200, result.text
    if stream:
        bodies = [json.loads(line[6:])["response"] for line in result.iter_lines() if line.startswith("data: {")]
    else:
        bodies = [result.json()]
    assert len(bodies) == (2 if stream else 1)
    for body in bodies:
        assert body["text"]["format"] == _JSON_SCHEMA_FORMAT
        Response.model_validate(body)


def test_responses_endpoint_streaming_mid_stream_error(
    client: TestClient,
    master_key_header: dict[str, str],
    responses_request_body: dict[str, Any],
) -> None:
    """Streaming errors emit SSE error events without DONE marker."""

    responses_request_body["stream"] = True
    events = [_FakeStreamEvent("response.created", {"event": "created"})]

    with patch(
        "gateway.api.routes.responses.aresponses",
        new_callable=AsyncMock,
        return_value=_make_failing_stream(events, RuntimeError("stream boom")),
    ):
        resp = client.post(f"{API_ROOT}/responses", json=responses_request_body, headers=master_key_header)

    assert resp.status_code == 200
    lines = list(resp.iter_lines())
    assert "event: response.created" in lines
    assert "event: error" in lines
    assert any(line.startswith('data: {"error"') for line in lines)
    assert "data: [DONE]" not in lines
