"""Tests for the /api/v1/messages gateway endpoint."""

from typing import Any
from unittest.mock import AsyncMock, patch

import anthropic
import httpx2
import pytest
from any_llm.types.messages import (
    MessageResponse,
    MessageUsage,
    TextBlock,
    ToolUseBlock,
)
from fastapi.testclient import TestClient

from gateway.api.routes.messages import CountTokensRequest
from gateway.core.config import API_KEY_HEADER, API_ROOT, API_VERSION, GatewayConfig
from gateway.exceptions import TenancyError


def _make_message_response(**overrides: Any) -> MessageResponse:
    defaults: dict[str, Any] = {
        "id": "msg_test123",
        "type": "message",
        "role": "assistant",
        "content": [TextBlock(type="text", text="Hello!")],
        "model": "claude-3-5-sonnet",
        "stop_reason": "end_turn",
        "usage": MessageUsage(input_tokens=10, output_tokens=5),
    }
    defaults.update(overrides)
    return MessageResponse(**defaults)


def test_messages_endpoint_basic_completion(
    client: TestClient,
    master_key_header: dict[str, str],
    test_user: dict[str, Any],
    messages_request_body: dict[str, Any],
) -> None:
    """Test basic non-streaming completion and authenticated prompt-cache-key scoping."""
    mock_response = _make_message_response()
    messages_request_body["metadata"] = {"user_id": "test-user"}
    messages_request_body["prompt_cache_key"] = "tenant-session-123"
    mock_amessages = AsyncMock(return_value=mock_response)

    with patch("gateway.api.routes.messages.amessages", new=mock_amessages):
        response = client.post(
            f"{API_ROOT}/messages",
            json=messages_request_body,
            headers=master_key_header,
        )

    assert response.status_code == 200
    assert mock_amessages.await_args is not None
    scoped_cache_key = mock_amessages.await_args.kwargs["prompt_cache_key"]
    assert scoped_cache_key != "tenant-session-123"
    assert len(scoped_cache_key) == 64
    data = response.json()
    assert data["type"] == "message"
    assert data["role"] == "assistant"
    assert data["content"][0]["type"] == "text"
    assert data["content"][0]["text"] == "Hello!"
    assert data["stop_reason"] == "end_turn"


def test_messages_endpoint_requires_auth(
    client: TestClient,
    messages_request_body: dict[str, Any],
) -> None:
    """Test that the endpoint requires authentication."""
    response = client.post(
        f"{API_ROOT}/messages",
        json=messages_request_body,
    )
    assert response.status_code == 401


def test_messages_endpoint_master_key_requires_user(
    client: TestClient,
    master_key_header: dict[str, str],
    messages_request_body: dict[str, Any],
) -> None:
    """Test that master key auth requires user_id in metadata."""
    mock_response = _make_message_response()

    with patch("gateway.api.routes.messages.amessages", new_callable=AsyncMock, return_value=mock_response):
        response = client.post(
            f"{API_ROOT}/messages",
            json=messages_request_body,
            headers=master_key_header,
        )

    assert response.status_code == 400
    detail = response.json()
    assert detail["error"]["type"] == "invalid_request_error"


def test_messages_endpoint_validation_error(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """A request missing a field is refused as Anthropic refuses one: a 400 naming the field."""
    response = client.post(
        f"{API_ROOT}/messages",
        json={"model": "anthropic:claude-3-5-sonnet"},
        headers=master_key_header,
    )
    assert response.status_code == 400
    assert response.headers["Otari-Error-Code"] == "invalid_request"
    assert response.json() == {
        "type": "error",
        "error": {"type": "invalid_request_error", "message": "messages: Field required; max_tokens: Field required"},
        "code": "invalid_request",
    }


def _sdk(client: TestClient, api_key: str) -> anthropic.Anthropic:
    """Anthropic's SDK, sending its requests through the test app (see ``test_files_endpoint.anthropic_sdk``)."""

    def forward(request: httpx2.Request) -> httpx2.Response:
        sent = client.request(
            request.method, str(request.url), headers=request.headers.multi_items(), content=request.read()
        )
        return httpx2.Response(sent.status_code, headers=sent.headers.multi_items(), content=sent.content)

    return anthropic.Anthropic(
        base_url=f"{client.base_url}{API_ROOT.removesuffix(f'/{API_VERSION}')}",
        api_key=api_key,
        http_client=httpx2.Client(transport=httpx2.MockTransport(forward)),
        max_retries=0,
    )


def test_the_anthropic_sdk_reads_a_refusal_s_type_and_message(client: TestClient) -> None:
    with pytest.raises(anthropic.AuthenticationError) as refused:
        _sdk(client, "sk-wrong").messages.create(
            model="anthropic:claude-3-5-sonnet", max_tokens=8, messages=[{"role": "user", "content": "hi"}]
        )

    assert refused.value.body == {
        "type": "error",
        "error": {"type": "authentication_error", "message": "Invalid API key"},
    }


def test_the_anthropic_sdk_reads_a_validation_failure(client: TestClient, test_config: GatewayConfig) -> None:
    assert test_config.master_key is not None
    with pytest.raises(anthropic.BadRequestError) as refused:
        _sdk(client, test_config.master_key).messages.create(
            model="anthropic:claude-3-5-sonnet", max_tokens=8, messages=[]
        )

    assert isinstance(refused.value.body, dict)
    assert refused.value.body["error"]["type"] == "invalid_request_error"
    assert refused.value.body["error"]["message"].startswith("messages: ")


class _NotFound(TenancyError):
    status_code = 404


@pytest.mark.parametrize(
    ("raised", "status_code", "error", "retry_after"),
    [
        (_NotFound("no such workspace"), 404, {"type": "not_found_error", "message": "no such workspace"}, None),
        (RuntimeError("secret internals"), 500, {"type": "api_error", "message": "Internal server error"}, None),
    ],
    ids=["tenancy", "unexpected"],
)
def test_an_error_no_one_rendered_still_answers_in_anthropic_s_envelope(
    client: TestClient,
    api_key_header: dict[str, str],
    raised: Exception,
    status_code: int,
    error: dict[str, str],
    retry_after: str | None,
) -> None:
    with patch("gateway.api.routes.messages.resolve_request_context", new=AsyncMock(side_effect=raised)):
        response = client.post(
            f"{API_ROOT}/messages",
            json={
                "model": "anthropic:claude-3-5-sonnet",
                "max_tokens": 8,
                "messages": [{"role": "user", "content": "hi"}],
            },
            headers=api_key_header,
        )

    assert response.status_code == status_code
    assert response.json() == {"type": "error", "error": error}
    assert response.headers.get("Retry-After") == retry_after


def test_messages_endpoint_with_tools(
    client: TestClient,
    master_key_header: dict[str, str],
    test_user: dict[str, Any],
) -> None:
    """Test message completion with tools."""
    tool_use_response = _make_message_response(
        content=[
            ToolUseBlock(
                type="tool_use",
                id="toolu_123",
                name="get_weather",
                input={"city": "London"},
            )
        ],
        stop_reason="tool_use",
    )

    request_body = {
        "model": "anthropic:claude-3-5-sonnet",
        "messages": [{"role": "user", "content": "What's the weather?"}],
        "max_tokens": 1024,
        "tools": [
            {
                "name": "get_weather",
                "description": "Get weather info",
                "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
            }
        ],
        "metadata": {"user_id": "test-user"},
    }

    with patch("gateway.api.routes.messages.amessages", new_callable=AsyncMock, return_value=tool_use_response):
        response = client.post(
            f"{API_ROOT}/messages",
            json=request_body,
            headers=master_key_header,
        )

    assert response.status_code == 200
    data = response.json()
    assert data["stop_reason"] == "tool_use"
    assert data["content"][0]["type"] == "tool_use"
    assert data["content"][0]["name"] == "get_weather"


def test_messages_endpoint_provider_error_format(
    client: TestClient,
    master_key_header: dict[str, str],
    test_user: dict[str, Any],
    messages_request_body: dict[str, Any],
) -> None:
    """Test that provider errors are returned in Anthropic error format."""
    messages_request_body["metadata"] = {"user_id": "test-user"}

    with patch(
        "gateway.api.routes.messages.amessages",
        new_callable=AsyncMock,
        side_effect=RuntimeError("Provider unavailable"),
    ):
        response = client.post(
            f"{API_ROOT}/messages",
            json=messages_request_body,
            headers=master_key_header,
        )

    assert response.status_code == 500
    detail = response.json()
    assert detail["type"] == "error"
    assert detail["error"]["type"] == "api_error"


def test_messages_endpoint_rejected_param_is_a_400_naming_it(
    client: TestClient,
    master_key_header: dict[str, str],
    test_user: dict[str, Any],
    messages_request_body: dict[str, Any],
) -> None:
    """A param the resolved provider's SDK has no keyword for is the caller's to
    fix, so it is a 400 rather than the generic 500 this format falls back to.

    Pinned here as well as on the chat route because the classification is shared
    (``UpstreamFailure.mapping``) while the envelope is not: this format renders
    the mapped status as an Anthropic ``invalid_request_error`` body, which the
    chat tests cannot show.
    """
    messages_request_body["metadata"] = {"user_id": "test-user"}

    with patch(
        "gateway.api.routes.messages.amessages",
        new_callable=AsyncMock,
        side_effect=TypeError("AsyncMessages.create() got an unexpected keyword argument 'seed'"),
    ):
        response = client.post(
            f"{API_ROOT}/messages",
            json=messages_request_body,
            headers=master_key_header,
        )

    assert response.status_code == 400
    detail = response.json()
    assert detail["error"]["type"] == "invalid_request_error"
    assert "'seed'" in detail["error"]["message"]
    assert "AsyncMessages" not in detail["error"]["message"]


def test_messages_endpoint_provider_error_streaming(
    client: TestClient,
    master_key_header: dict[str, str],
    test_user: dict[str, Any],
    messages_request_body: dict[str, Any],
) -> None:
    """Provider errors raised before the stream starts return an HTTP error
    in Anthropic format, not an uncaught 500 leaking into the SSE channel.
    """
    messages_request_body["metadata"] = {"user_id": "test-user"}
    messages_request_body["stream"] = True

    with patch(
        "gateway.api.routes.messages.amessages",
        new_callable=AsyncMock,
        side_effect=RuntimeError("Provider unavailable"),
    ):
        response = client.post(
            f"{API_ROOT}/messages",
            json=messages_request_body,
            headers=master_key_header,
        )

    assert response.status_code == 500
    detail = response.json()
    assert detail["type"] == "error"
    assert detail["error"]["type"] == "api_error"


def test_messages_endpoint_bearer_auth(
    client: TestClient,
    api_key_obj: dict[str, Any],
    messages_request_body: dict[str, Any],
) -> None:
    """Test authentication via standard Bearer token."""
    mock_response = _make_message_response()

    with patch("gateway.api.routes.messages.amessages", new_callable=AsyncMock, return_value=mock_response):
        response = client.post(
            f"{API_ROOT}/messages",
            json=messages_request_body,
            headers={API_KEY_HEADER: f"Bearer {api_key_obj['key']}"},
        )

    assert response.status_code == 200


def _claude_code_request_body() -> dict[str, Any]:
    """A request shaped the way Claude Code sends it: a structured ``system``
    block with cache_control, tool definitions, and ``metadata.user_id``.
    """
    return {
        "model": "anthropic:claude-3-5-sonnet",
        "max_tokens": 1024,
        "system": [
            {
                "type": "text",
                "text": "You are Claude Code, Anthropic's official CLI.",
                "cache_control": {"type": "ephemeral"},
            }
        ],
        "messages": [{"role": "user", "content": "List the files here."}],
        "tools": [
            {
                "name": "Bash",
                "description": "Run a shell command",
                "input_schema": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            }
        ],
        "metadata": {"user_id": "test-user"},
    }


def test_messages_endpoint_claude_code_shape(
    client: TestClient,
    master_key_header: dict[str, str],
    test_user: dict[str, Any],
) -> None:
    """A realistic Claude Code request (system blocks + tools) completes."""
    mock_response = _make_message_response()

    with patch("gateway.api.routes.messages.amessages", new_callable=AsyncMock, return_value=mock_response):
        response = client.post(
            f"{API_ROOT}/messages",
            json=_claude_code_request_body(),
            headers=master_key_header,
        )

    assert response.status_code == 200
    assert response.json()["type"] == "message"


# What Claude Code actually sends: client telemetry, not a user id, so it can
# never equal an Otari user id and no provisioned user makes it match.
_CLAUDE_CODE_TELEMETRY_USER_ID = '{"device_id":"9f2c","account_uuid":"","session_id":"7b1e-4a"}'


def test_messages_telemetry_user_id_rejected_by_default(
    client: TestClient,
    api_key_obj: dict[str, Any],
) -> None:
    """Strict default: a key naming a different 'user' is rejected (403)."""
    body = _claude_code_request_body()
    body["metadata"] = {"user_id": _CLAUDE_CODE_TELEMETRY_USER_ID}

    with patch("gateway.api.routes.messages.amessages", new_callable=AsyncMock, return_value=_make_message_response()):
        response = client.post(
            f"{API_ROOT}/messages",
            json=body,
            headers={API_KEY_HEADER: f"Bearer {api_key_obj['key']}"},
        )

    assert response.status_code == 403


def test_messages_telemetry_user_id_allowed_by_per_key_override(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """A key overriding reject_user_mismatch to false completes while the
    deployment stays strict.

    The deployment-wide reject_user_mismatch is left at its default, so this is the
    per-key exception rather than a deployment-wide relaxation (issue #493).
    """
    created = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "claude-code", "user_id": "cc-user", "reject_user_mismatch": False},
        headers=master_key_header,
    )
    assert created.status_code == 200
    lenient_key = created.json()["key"]

    body = _claude_code_request_body()
    body["metadata"] = {"user_id": _CLAUDE_CODE_TELEMETRY_USER_ID}

    with patch("gateway.api.routes.messages.amessages", new_callable=AsyncMock, return_value=_make_message_response()):
        response = client.post(
            f"{API_ROOT}/messages",
            json=body,
            headers={API_KEY_HEADER: f"Bearer {lenient_key}"},
        )

    assert response.status_code == 200, response.text

    # A second, unflagged key on the same deployment is still rejected.
    strict = client.post(f"{API_ROOT}/keys", json={"key_name": "strict"}, headers=master_key_header)
    assert strict.status_code == 200, strict.text
    with patch("gateway.api.routes.messages.amessages", new_callable=AsyncMock, return_value=_make_message_response()):
        strict_response = client.post(
            f"{API_ROOT}/messages",
            json=body,
            headers={API_KEY_HEADER: f"Bearer {strict.json()['key']}"},
        )
    assert strict_response.status_code == 403


def test_messages_per_key_override_re_tightens_a_lenient_deployment(
    client: TestClient,
    master_key_header: dict[str, str],
    test_config: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The override works in both directions: a key pinned strict is still rejected
    on a deployment that relaxed the check globally."""
    monkeypatch.setattr(test_config, "reject_user_mismatch", False)
    created = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "pinned-strict", "reject_user_mismatch": True},
        headers=master_key_header,
    )
    assert created.status_code == 200, created.text

    body = _claude_code_request_body()
    body["metadata"] = {"user_id": _CLAUDE_CODE_TELEMETRY_USER_ID}

    with patch("gateway.api.routes.messages.amessages", new_callable=AsyncMock, return_value=_make_message_response()):
        response = client.post(
            f"{API_ROOT}/messages",
            json=body,
            headers={API_KEY_HEADER: f"Bearer {created.json()['key']}"},
        )

    assert response.status_code == 403


def test_count_tokens_basic(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """count_tokens returns a positive integer input-token estimate."""
    response = client.post(
        f"{API_ROOT}/messages/count_tokens",
        json={
            "model": "anthropic:claude-3-5-sonnet",
            "messages": [{"role": "user", "content": "Hello, world!"}],
        },
        headers=master_key_header,
    )

    assert response.status_code == 200
    data = response.json()
    assert isinstance(data["input_tokens"], int)
    assert data["input_tokens"] > 0


def test_count_tokens_counts_an_inline_image_at_an_allowance(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """A 400,000 character image would count 100,000 tokens at four characters each, where it bills a few thousand."""
    response = client.post(
        f"{API_ROOT}/messages/count_tokens",
        json={
            "model": "anthropic:claude-3-5-sonnet",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": "image/png", "data": "A" * 400_000},
                        },
                        {"type": "text", "text": "hi"},
                    ],
                }
            ],
        },
        headers=master_key_header,
    )

    assert response.status_code == 200
    assert response.json()["input_tokens"] < 2_500


def test_count_tokens_counts_an_inline_pdf_by_pages(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """A 400,000 character scanned 2-page PDF counts by its pages (~3,000 tokens), not its base64 length."""
    import base64

    blob = b"\x00" * 300_000
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>",
        f"<< /Length {len(blob)} >>\nstream\n".encode("ascii") + blob + b"\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for idx, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode("ascii") + body + b"\nendobj\n")
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))
    pdf_b64 = base64.b64encode(bytes(out)).decode("ascii")

    response = client.post(
        f"{API_ROOT}/messages/count_tokens",
        json={
            "model": "anthropic:claude-3-5-sonnet",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "document",
                            "source": {"type": "base64", "media_type": "application/pdf", "data": pdf_b64},
                        },
                        {"type": "text", "text": "hi"},
                    ],
                }
            ],
        },
        headers=master_key_header,
    )

    assert response.status_code == 200
    assert 3_000 <= response.json()["input_tokens"] < 4_000


def test_count_tokens_accepts_a_union_typed_tool_schema(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """A JSON Schema union type is a list, which a count must read without hashing it."""
    response = client.post(
        f"{API_ROOT}/messages/count_tokens",
        json={
            "model": "anthropic:claude-3-5-sonnet",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [
                {
                    "name": "f",
                    "description": "d",
                    "input_schema": {"type": "object", "properties": {"x": {"type": ["string", "null"]}}},
                }
            ],
        },
        headers=master_key_header,
    )

    assert response.status_code == 200, response.text
    assert response.json()["input_tokens"] >= 1


def test_count_tokens_counts_an_image_shaped_tool_use_input_at_its_length(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """A tool call's input is caller data, so an image shape in it cannot hide a megabyte from the count."""
    response = client.post(
        f"{API_ROOT}/messages/count_tokens",
        json={
            "model": "anthropic:claude-3-5-sonnet",
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "t1",
                            "name": "f",
                            "input": {
                                "type": "image",
                                "source": {"type": "base64", "media_type": "image/png", "data": "A" * 400_000},
                            },
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}],
                },
            ],
        },
        headers=master_key_header,
    )

    assert response.status_code == 200, response.text
    assert response.json()["input_tokens"] > 90_000


def test_count_tokens_accepts_context_management_and_betas(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """Token-count requests accept the same context-management controls as messages."""
    assert "context_management" in CountTokensRequest.model_fields
    assert "betas" in CountTokensRequest.model_fields

    response = client.post(
        f"{API_ROOT}/messages/count_tokens",
        json={
            "model": "anthropic:claude-opus-5",
            "messages": [{"role": "user", "content": "Hello"}],
            "context_management": {
                "edits": [{"type": "compact_20260112", "trigger": {"type": "input_tokens", "value": 50_000}}]
            },
            "betas": ["compact-2026-01-12"],
        },
        headers=master_key_header,
    )

    assert response.status_code == 200
    assert response.json()["input_tokens"] > 0


def test_count_tokens_requires_auth(client: TestClient) -> None:
    """count_tokens rejects unauthenticated callers."""
    response = client.post(
        f"{API_ROOT}/messages/count_tokens",
        json={
            "model": "anthropic:claude-3-5-sonnet",
            "messages": [{"role": "user", "content": "Hello"}],
        },
    )
    assert response.status_code == 401


def test_count_tokens_validation_error(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """Missing required fields produce an Anthropic 400 before any counting."""
    response = client.post(
        f"{API_ROOT}/messages/count_tokens",
        json={"model": "anthropic:claude-3-5-sonnet"},
        headers=master_key_header,
    )
    assert response.status_code == 400
    assert response.json()["error"] == {"type": "invalid_request_error", "message": "messages: Field required"}


def test_count_tokens_scales_with_input(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """A longer prompt yields a strictly larger token estimate."""
    short = client.post(
        f"{API_ROOT}/messages/count_tokens",
        json={
            "model": "anthropic:claude-3-5-sonnet",
            "messages": [{"role": "user", "content": "Hi"}],
        },
        headers=master_key_header,
    ).json()["input_tokens"]

    long = client.post(
        f"{API_ROOT}/messages/count_tokens",
        json={
            "model": "anthropic:claude-3-5-sonnet",
            "messages": [{"role": "user", "content": "Hello " * 200}],
        },
        headers=master_key_header,
    ).json()["input_tokens"]

    with_extras = client.post(
        f"{API_ROOT}/messages/count_tokens",
        json=_claude_code_request_body(),
        headers=master_key_header,
    ).json()["input_tokens"]

    assert long > short
    assert with_extras > 0


def test_count_tokens_bearer_auth(
    client: TestClient,
    api_key_obj: dict[str, Any],
) -> None:
    """count_tokens authenticates via the standard ``Authorization: Bearer``
    header, which is what Claude Code sends when ANTHROPIC_AUTH_TOKEN is set.
    """
    response = client.post(
        f"{API_ROOT}/messages/count_tokens",
        json={
            "model": "anthropic:claude-3-5-sonnet",
            "messages": [{"role": "user", "content": "Hello"}],
        },
        headers={"Authorization": f"Bearer {api_key_obj['key']}"},
    )
    assert response.status_code == 200
    assert response.json()["input_tokens"] > 0
