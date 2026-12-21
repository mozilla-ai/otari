"""The error text a usage row stores gets the redaction the HTTP detail gets.

``UsageLog.error_message`` is read back by every member of a workspace through
``/api/v1/organizations/me/usage`` (a viewer included), while the HTTP detail
for the same failure was the only copy being redacted. These pin the persisted
copy: key material, URLs and account identifiers are masked, an echoed request
payload is replaced by the fixed detail, and the length is capped, so the row
carries what went wrong and not what served the request.
"""

from typing import Any

import httpx2
import pytest
from fastapi.testclient import TestClient
from mistralai.client.errors import SDKError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.routes._pipeline import log_usage
from gateway.core.error_details import ProviderDetail
from gateway.services.upstream_redaction import MAX_EXPOSED_DETAIL_CHARS

from .test_log_usage_commit_scope import StubLogWriter
from .test_usage_status_code import _chat, _error_rows, _upstream_fails

_KEY = "sk-proj-abcdefghijklmnopqrstuvwxyz0123456789"
_URL = "https://llm.internal.example:8443/v1/chat/completions"
_ORG = "org-abc123def456"


class _LeakyError(Exception):
    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body: str | None = None


@pytest.mark.parametrize("stream", [False, True])
def test_stored_error_masks_credentials_topology_and_account(
    client: TestClient,
    api_key_header: dict[str, str],
    master_key_header: dict[str, str],
    test_user: dict[str, Any],
    stream: bool,
) -> None:
    message = f"Incorrect API key {_KEY} for {_ORG} at {_URL}; check the model name"
    with _upstream_fails(_LeakyError(message)):
        _chat(client, api_key_header, stream=stream)

    rows = _error_rows(client, master_key_header)
    assert len(rows) == 1
    stored = rows[0]["error_message"]
    assert _KEY not in stored
    assert _URL not in stored
    assert _ORG not in stored
    assert "[redacted]" in stored
    assert "check the model name" in stored


@pytest.mark.parametrize("stream", [False, True])
def test_usage_row_keeps_the_mistral_error_without_the_sdk_body(
    client: TestClient,
    api_key_header: dict[str, str],
    master_key_header: dict[str, str],
    test_user: dict[str, Any],
    stream: bool,
) -> None:
    message = "temperature is controlled by reasoning_effort for this model; omit it or use 1.0."
    response = httpx2.Response(400, json={"message": message, "request_body": {"content": "secret prompt"}})
    with _upstream_fails(SDKError("API error occurred", response, response.text)):
        _chat(client, api_key_header, stream=stream)

    [row] = _error_rows(client, master_key_header)
    assert row["status_code"] == 400
    assert row["error_message"] == message


def test_usage_row_does_not_share_unmarked_prompt_text_in_a_provider_message(
    client: TestClient,
    api_key_header: dict[str, str],
    master_key_header: dict[str, str],
    test_user: dict[str, Any],
) -> None:
    message = "temperature is controlled by reasoning_effort for this model; omit it or use 1.0. Private meeting notes"
    response = httpx2.Response(400, json={"message": message})
    with _upstream_fails(SDKError("API error occurred", response, response.text)):
        _chat(client, api_key_header)

    [row] = _error_rows(client, master_key_header)
    assert row["error_message"] == ProviderDetail.ERROR


@pytest.mark.parametrize("body", ["<html>Bad Request</html>", "{invalid", "{}"])
def test_usage_row_preserves_the_redacted_diagnostic_when_the_body_has_no_message(
    client: TestClient,
    api_key_header: dict[str, str],
    master_key_header: dict[str, str],
    test_user: dict[str, Any],
    body: str,
) -> None:
    error = _LeakyError(f"Model unavailable at {_URL}")
    error.body = body
    with _upstream_fails(error):
        _chat(client, api_key_header)

    [row] = _error_rows(client, master_key_header)
    assert row["error_message"] == "Model unavailable at [redacted]"


def test_stored_error_drops_an_echoed_request_payload(
    client: TestClient,
    api_key_header: dict[str, str],
    master_key_header: dict[str, str],
    test_user: dict[str, Any],
) -> None:
    """A provider that reflects the request back must not put another member's
    prompt on a row every member can read."""
    prompt = "the quarterly numbers nobody else should see"
    with _upstream_fails(_LeakyError(f'messages.0.content: Input should be a string, input_value="{prompt}"')):
        _chat(client, api_key_header)

    rows = _error_rows(client, master_key_header)
    assert len(rows) == 1
    assert rows[0]["error_message"] == ProviderDetail.ERROR
    assert prompt not in rows[0]["error_message"]


@pytest.mark.asyncio
async def test_log_usage_caps_the_stored_error_and_keeps_gateway_reasons(async_db: AsyncSession) -> None:
    writer = StubLogWriter()
    common: dict[str, Any] = {
        "db": async_db,
        "log_writer": writer,
        "api_key_id": None,
        "model": "gpt-4o",
        "provider": "openai",
        "endpoint": "/v1/chat/completions",
    }

    await log_usage(**common, error="x " * 2000)
    await log_usage(**common, error="Provider timeout")
    await log_usage(**common, error=None)

    capped, gateway_reason, success = writer.logs
    assert len(capped.error_message or "") <= MAX_EXPOSED_DETAIL_CHARS
    assert capped.status == "error"
    assert gateway_reason.error_message == "Provider timeout"
    assert success.error_message is None
    assert success.status == "success"
