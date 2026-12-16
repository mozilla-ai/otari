"""Errors on the OpenAI-compatible inference routes carry the ``error`` object OpenAI's SDKs read."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException, status
from starlette.requests import Request

from gateway.api.error_body import BodyHTTPException, openai_error
from gateway.api.routes.chat import chat_completions
from gateway.api.routes.messages import create_message
from gateway.api.routes.playground import playground_chat_completions
from gateway.api.routes.responses import create_response
from gateway.core.config import REQUEST_ID_HEADER
from gateway.core.error_codes import (
    BILLING_URL_HEADER,
    ERROR_CODE_HEADER,
    INSUFFICIENT_FUNDS,
    PRICING_REQUIRED,
    ErrorKind,
    error_headers,
)
from gateway.main import _http_exception_handler


def _request(endpoint: Any) -> Request:
    scope: dict[str, Any] = {"type": "http", "method": "POST", "path": "/x", "headers": [], "query_string": b""}
    if endpoint is not None:
        scope["route"] = SimpleNamespace(endpoint=endpoint)
    scope["otari.request_id"] = "req-1"
    return Request(scope)


async def _body(endpoint: Any, exc: Exception) -> tuple[dict[str, Any], Any]:
    response = await _http_exception_handler(_request(endpoint), exc)
    return json.loads(bytes(response.body)), response


@pytest.mark.parametrize("endpoint", [chat_completions, create_response])
@pytest.mark.asyncio
async def test_a_refusal_gets_an_openai_error_beside_its_top_level_fields(endpoint: Any) -> None:
    url = "https://otari.example/billing"
    exc = HTTPException(
        status.HTTP_402_PAYMENT_REQUIRED,
        "Insufficient funds.",
        headers=error_headers(INSUFFICIENT_FUNDS, billing_url=url),
    )

    body, response = await _body(endpoint, exc)

    assert body == {
        "detail": "Insufficient funds.",
        "code": INSUFFICIENT_FUNDS,
        "billing_url": url,
        "error": {
            "message": "Insufficient funds.",
            "type": "invalid_request_error",
            "detail": "Insufficient funds.",
            "code": INSUFFICIENT_FUNDS,
            "billing_url": url,
        },
    }
    assert response.headers[ERROR_CODE_HEADER] == INSUFFICIENT_FUNDS
    assert response.headers[BILLING_URL_HEADER] == url
    assert response.headers[REQUEST_ID_HEADER] == "req-1"


@pytest.mark.asyncio
async def test_no_billing_link_is_invented() -> None:
    exc = HTTPException(402, "Price it first.", headers=error_headers(PRICING_REQUIRED))

    body, _ = await _body(create_response, exc)

    assert "billing_url" not in body
    assert "billing_url" not in body["error"]
    assert body["error"]["code"] == PRICING_REQUIRED


@pytest.mark.asyncio
async def test_an_error_with_no_code_still_has_a_message() -> None:
    body, _ = await _body(chat_completions, HTTPException(400, "Bad."))

    assert body == {
        "detail": "Bad.",
        "error": {"message": "Bad.", "type": "invalid_request_error", "detail": "Bad."},
    }


@pytest.mark.asyncio
async def test_a_structured_detail_gives_its_message() -> None:
    detail = {"message": "Blocked.", "code": "guardrail_violation"}

    body, _ = await _body(chat_completions, HTTPException(403, detail))

    assert body["detail"] == detail
    assert body["error"]["message"] == "Blocked."
    assert body["error"]["type"] == "permission_error"


@pytest.mark.parametrize("endpoint", [playground_chat_completions, create_message, None])
@pytest.mark.asyncio
async def test_any_other_route_is_unchanged(endpoint: Any) -> None:
    exc = HTTPException(402, "Insufficient funds.", headers=error_headers(INSUFFICIENT_FUNDS))

    body, _ = await _body(endpoint, exc)

    assert body == {"detail": "Insufficient funds.", "code": INSUFFICIENT_FUNDS}


@pytest.mark.asyncio
async def test_a_route_that_builds_its_own_body_keeps_it() -> None:
    own = {"type": "error", "error": {"type": "invalid_request_error", "message": "Own."}}

    body, _ = await _body(chat_completions, BodyHTTPException(400, own))

    assert body == own


def test_every_kind_has_a_type() -> None:
    for kind, status_code in [
        (ErrorKind.API, 500),
        (ErrorKind.AUTHENTICATION, 401),
        (ErrorKind.INVALID_REQUEST, 400),
        (ErrorKind.NOT_FOUND, 404),
        (ErrorKind.PERMISSION, 403),
        (ErrorKind.RATE_LIMIT, 429),
        (ErrorKind.REQUEST_TOO_LARGE, 413),
    ]:
        assert ErrorKind.from_status(status_code) is kind
        assert openai_error(status_code, "x", None, None)["type"].endswith("_error")
