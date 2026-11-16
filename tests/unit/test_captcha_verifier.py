"""The Turnstile check: what it sends Cloudflare, and how each answer is read."""

import logging
from collections.abc import Callable
from urllib.parse import parse_qs

import httpx
import pytest
from pydantic import SecretStr

from gateway.exceptions.identity_exceptions import CaptchaFailedError, CaptchaUnavailableError
from gateway.log_config import logger as gateway_logger
from gateway.services.identity import CaptchaAction, CaptchaVerifier
from gateway.services.identity._captcha import MAX_REPLY_BYTES, SITEVERIFY_URL

SECRET = "0x-the-deployments-turnstile-secret"  # pragma: allowlist secret
TOKEN = "a-widget-token"


def _verifier(handler: Callable[[httpx.Request], httpx.Response]) -> CaptchaVerifier:
    return CaptchaVerifier(secret_key=SecretStr(SECRET), transport=httpx.MockTransport(handler))


def _answer(payload: dict[str, object]) -> Callable[[httpx.Request], httpx.Response]:
    return lambda _request: httpx.Response(200, json=payload)


@pytest.mark.asyncio
async def test_an_accepted_token_passes_and_is_sent_once_without_the_client_address() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"success": True, "action": "signup", "error-codes": []})

    await _verifier(handler).verify(TOKEN, action=CaptchaAction.SIGNUP)

    [request] = seen
    assert request.method == "POST"
    assert str(request.url) == SITEVERIFY_URL
    form = parse_qs(request.content.decode())
    assert form == {"secret": [SECRET], "response": [TOKEN]}
    assert "remoteip" not in form


@pytest.mark.asyncio
async def test_a_reply_without_an_action_passes_as_cloudflares_test_keys_answer() -> None:
    await _verifier(_answer({"success": True, "hostname": "example.com"})).verify(
        TOKEN, action=CaptchaAction.RESEND_VERIFICATION
    )


@pytest.mark.asyncio
async def test_no_secret_means_no_check_and_no_call() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("Cloudflare must not be asked")

    verifier = CaptchaVerifier(secret_key=None, transport=httpx.MockTransport(handler))

    assert not verifier.required
    await verifier.verify(None, action=CaptchaAction.SIGNUP)


@pytest.mark.parametrize("token", [None, ""])
@pytest.mark.asyncio
async def test_a_missing_token_is_refused_without_asking_cloudflare(token: str | None) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("Cloudflare must not be asked")

    with pytest.raises(CaptchaFailedError):
        await _verifier(handler).verify(token, action=CaptchaAction.SIGNUP)


@pytest.mark.parametrize(
    "payload",
    [
        {"success": False, "error-codes": ["invalid-input-response"]},
        {"success": False, "error-codes": ["timeout-or-duplicate"]},
        {"success": False, "error-codes": []},
        {"success": False},
    ],
)
@pytest.mark.asyncio
async def test_a_refused_token_is_the_visitors_to_fix(payload: dict[str, object]) -> None:
    with pytest.raises(CaptchaFailedError) as raised:
        await _verifier(_answer(payload)).verify(TOKEN, action=CaptchaAction.SIGNUP)
    assert raised.value.status_code == 400
    assert raised.value.error_code == "captcha_failed"


@pytest.mark.asyncio
async def test_a_token_issued_for_another_action_is_refused() -> None:
    with pytest.raises(CaptchaFailedError):
        await _verifier(_answer({"success": True, "action": "signup"})).verify(
            TOKEN, action=CaptchaAction.RESEND_VERIFICATION
        )


@pytest.mark.parametrize("codes", [["invalid-input-secret"], ["missing-input-secret"], ["internal-error"]])
@pytest.mark.asyncio
async def test_a_refused_secret_or_cloudflare_failure_fails_closed(codes: list[str]) -> None:
    with pytest.raises(CaptchaUnavailableError) as raised:
        await _verifier(_answer({"success": False, "error-codes": codes})).verify(TOKEN, action=CaptchaAction.SIGNUP)
    assert raised.value.status_code == 503
    assert raised.value.error_code == "captcha_unavailable"


def _timeout(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("timed out", request=request)


def _unreachable(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("connection refused", request=request)


@pytest.mark.parametrize(
    "handler",
    [
        _timeout,
        _unreachable,
        lambda _request: httpx.Response(500),
        lambda _request: httpx.Response(302, headers={"Location": "https://elsewhere.example/"}),
        lambda _request: httpx.Response(200, content=b"not json"),
        lambda _request: httpx.Response(200, json={"action": "signup"}),
        lambda _request: httpx.Response(200, content=b'{"success": true, "x": "' + b"9" * MAX_REPLY_BYTES + b'"}'),
    ],
)
@pytest.mark.asyncio
async def test_an_unusable_exchange_fails_closed(handler: Callable[[httpx.Request], httpx.Response]) -> None:
    with pytest.raises(CaptchaUnavailableError):
        await _verifier(handler).verify(TOKEN, action=CaptchaAction.SIGNUP)


@pytest.mark.asyncio
async def test_a_failure_logs_neither_the_token_nor_the_secret(caplog: pytest.LogCaptureFixture) -> None:
    gateway_logger.addHandler(caplog.handler)
    caplog.set_level(logging.DEBUG, logger="gateway")
    try:
        for handler in (_timeout, _answer({"success": False, "error-codes": ["invalid-input-secret"]})):
            with pytest.raises(CaptchaUnavailableError):
                await _verifier(handler).verify(TOKEN, action=CaptchaAction.SIGNUP)
    finally:
        gateway_logger.removeHandler(caplog.handler)

    assert "Turnstile" in caplog.text
    assert TOKEN not in caplog.text
    assert SECRET not in caplog.text
