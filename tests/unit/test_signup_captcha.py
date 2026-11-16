"""The Turnstile captcha on signup and on resending a verification link.

Unit rather than integration for the reason ``test_signup.py`` gives: the routes
and the identity behavior run unchanged on the SQLite file each test stands up.
Cloudflare is the one thing replaced, at its HTTP boundary, by a verifier built
on a mock transport in place of the deployment's own.
"""

import logging
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import parse_qs

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx2 import Response
from pydantic import SecretStr

from gateway.api.deps import get_captcha_verifier, get_signup_invite_port
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.log_config import logger as gateway_logger
from gateway.main import create_app
from gateway.services.identity import CaptchaVerifier

MASTER_KEY = "sk-test-master"
PASSWORD = "a-real-password"  # pragma: allowlist secret
SITE_KEY = "1x00000000000000000000AA"
SECRET_KEY = "1x0000000000000000000000000000000AA"  # pragma: allowlist secret
GOOD_TOKEN = "a-solved-widget-token"

_TOKEN_IN_LINK = re.compile(r"token=([\w-]+)")

Siteverify = Callable[[httpx.Request], httpx.Response]


def _cloudflare(seen: list[dict[str, list[str]]]) -> Siteverify:
    """Accept ``GOOD_TOKEN`` for whatever action it was sent with suffixed ``:<action>``, refuse anything else."""

    def handler(request: httpx.Request) -> httpx.Response:
        form = parse_qs(request.content.decode())
        seen.append(form)
        token, _, action = form["response"][0].partition(":")
        if token != GOOD_TOKEN:
            return httpx.Response(200, json={"success": False, "error-codes": ["invalid-input-response"]})
        return httpx.Response(200, json={"success": True, "action": action, "error-codes": []})

    return handler


@contextmanager
def _client(
    tmp_path: Path, *, captcha: bool, siteverify: Siteverify | None = None, open_signup: bool = False
) -> Iterator[TestClient]:
    config = GatewayConfig(
        database_url=f"sqlite:///{tmp_path / 'signup-captcha.db'}",
        master_key=MASTER_KEY,
        require_pricing=False,
        mail_transport="console",
        public_base_url="https://gw.example.com",
        open_signup=open_signup,
        turnstile_site_key=SITE_KEY if captcha else None,
        turnstile_secret_key=SecretStr(SECRET_KEY) if captcha else None,
    )
    app = create_app(config)
    if siteverify is not None:
        transport = httpx.MockTransport(siteverify)
        app.dependency_overrides[get_captcha_verifier] = lambda: CaptchaVerifier(
            secret_key=SecretStr(SECRET_KEY) if captcha else None, transport=transport
        )
    with TestClient(app) as client:
        yield client


def _add_member(client: TestClient, *, email: str) -> None:
    response = client.post(
        f"{API_ROOT}/organizations/me/members",
        json={"email": email, "role": "member"},
        headers={"Otari-Key": MASTER_KEY},
    )
    assert response.status_code == 201, response.text


def _post_capturing_mail(
    client: TestClient, caplog: pytest.LogCaptureFixture, path: str, body: dict[str, object]
) -> tuple[Response, str]:
    """POST and return the response with what the console mail transport logged meanwhile."""
    caplog.clear()
    gateway_logger.addHandler(caplog.handler)
    caplog.set_level(logging.INFO, logger="gateway")
    try:
        response = client.post(f"{API_ROOT}{path}", json=body)
    finally:
        gateway_logger.removeHandler(caplog.handler)
    return response, caplog.text


def test_with_no_captcha_configured_signup_and_resend_ask_for_none(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    def no_cloudflare(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("Cloudflare must not be asked")

    with _client(tmp_path, captcha=False, siteverify=no_cloudflare) as client:
        assert client.get(f"{API_ROOT}/bootstrap").json()["turnstile_site_key"] is None
        _add_member(client, email="ada@example.com")

        signup, mail = _post_capturing_mail(
            client, caplog, "/auth/signup", {"email": "ada@example.com", "password": PASSWORD}
        )
        assert signup.status_code == 200, signup.text
        assert _TOKEN_IN_LINK.search(mail)

        resend, mail = _post_capturing_mail(client, caplog, "/auth/resend-verification", {"email": "ada@example.com"})
        assert resend.status_code == 200, resend.text
        assert _TOKEN_IN_LINK.search(mail)


def test_a_solved_captcha_lets_signup_and_resend_through(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    seen: list[dict[str, list[str]]] = []
    with _client(tmp_path, captcha=True, siteverify=_cloudflare(seen)) as client:
        assert client.get(f"{API_ROOT}/bootstrap").json()["turnstile_site_key"] == SITE_KEY
        _add_member(client, email="ada@example.com")

        signup, mail = _post_capturing_mail(
            client,
            caplog,
            "/auth/signup",
            {"email": "ada@example.com", "password": PASSWORD, "captcha_token": f"{GOOD_TOKEN}:signup"},
        )
        assert signup.status_code == 200, signup.text
        assert _TOKEN_IN_LINK.search(mail)

        resend, mail = _post_capturing_mail(
            client,
            caplog,
            "/auth/resend-verification",
            {"email": "ada@example.com", "captcha_token": f"{GOOD_TOKEN}:resend_verification"},
        )
        assert resend.status_code == 200, resend.text
        assert _TOKEN_IN_LINK.search(mail)

    assert [form["secret"] for form in seen] == [[SECRET_KEY], [SECRET_KEY]]
    assert all("remoteip" not in form for form in seen)


@pytest.mark.parametrize("path", ["/auth/signup", "/auth/resend-verification"])
@pytest.mark.parametrize("token", [None, "", "a-forged-token"])
def test_a_missing_or_refused_token_is_a_400_that_sends_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, path: str, token: str | None
) -> None:
    seen: list[dict[str, list[str]]] = []
    with _client(tmp_path, captcha=True, siteverify=_cloudflare(seen)) as client:
        _add_member(client, email="ada@example.com")
        body: dict[str, object] = {"email": "ada@example.com", "password": PASSWORD}
        if token is not None:
            body["captcha_token"] = token

        response, mail = _post_capturing_mail(client, caplog, path, body)

    assert response.status_code == 400, response.text
    assert response.json() == {"detail": "Complete the captcha and try again", "code": "captcha_failed"}
    assert response.headers["Otari-Error-Code"] == "captcha_failed"
    assert not _TOKEN_IN_LINK.search(mail)
    # Cloudflare is asked only when there is a token to ask about.
    assert len(seen) == (1 if token else 0)


def test_a_token_solved_for_signup_does_not_resend_a_link(tmp_path: Path) -> None:
    with _client(tmp_path, captcha=True, siteverify=_cloudflare([])) as client:
        response = client.post(
            f"{API_ROOT}/auth/resend-verification",
            json={"email": "ada@example.com", "captcha_token": f"{GOOD_TOKEN}:signup"},
        )

    assert response.status_code == 400
    assert response.json()["code"] == "captcha_failed"


def test_the_refusal_is_the_same_whatever_the_address(tmp_path: Path) -> None:
    """Checked before the address is read, so it cannot tell a roster address from an unknown one."""
    with _client(tmp_path, captcha=True, siteverify=_cloudflare([])) as client:
        _add_member(client, email="ada@example.com")
        answers = [
            client.post(f"{API_ROOT}/auth/signup", json={"email": email, "password": PASSWORD})
            for email in ("ada@example.com", "nobody@example.com")
        ]

    assert [answer.status_code for answer in answers] == [400, 400]
    assert answers[0].json() == answers[1].json()


def test_an_invitation_does_not_stand_in_for_the_captcha(tmp_path: Path) -> None:
    class _Invites:
        async def invited_email(self, token: str) -> str | None:
            return "ada@example.com" if token == "tok" else None

    with _client(tmp_path, captcha=True, siteverify=_cloudflare([])) as client:
        app = client.app
        assert isinstance(app, FastAPI)
        app.dependency_overrides[get_signup_invite_port] = _Invites
        _add_member(client, email="ada@example.com")

        refused = client.post(
            f"{API_ROOT}/auth/signup", json={"email": "ada@example.com", "password": PASSWORD, "invite": "tok"}
        )
        accepted = client.post(
            f"{API_ROOT}/auth/signup",
            json={
                "email": "ada@example.com",
                "password": PASSWORD,
                "invite": "tok",
                "captcha_token": f"{GOOD_TOKEN}:signup",
            },
        )

    assert refused.status_code == 400
    assert refused.json()["code"] == "captcha_failed"
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["verified"] is True


@pytest.mark.parametrize("path", ["/auth/signup", "/auth/resend-verification"])
def test_an_unreachable_cloudflare_fails_closed_with_a_503_to_retry(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, path: str
) -> None:
    def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out", request=request)

    with _client(tmp_path, captcha=True, siteverify=unreachable) as client:
        _add_member(client, email="ada@example.com")
        response, logged = _post_capturing_mail(
            client,
            caplog,
            path,
            {"email": "ada@example.com", "password": PASSWORD, "captcha_token": "a-token-nobody-checked"},
        )

    assert response.status_code == 503
    assert response.json() == {
        "detail": "The captcha could not be checked right now. Try again in a moment",
        "code": "captcha_unavailable",
    }
    assert not _TOKEN_IN_LINK.search(logged)
    assert "a-token-nobody-checked" not in logged
    assert SECRET_KEY not in logged


def test_half_a_captcha_configuration_refuses_to_load() -> None:
    with pytest.raises(ValueError, match="must be set together"):
        GatewayConfig(turnstile_site_key=SITE_KEY)
    with pytest.raises(ValueError, match="must be set together"):
        GatewayConfig(turnstile_secret_key=SecretStr(SECRET_KEY))


def test_a_blank_key_reads_as_unset() -> None:
    """``${VAR}`` of an unset variable is an empty string, which must not count as half a pair."""
    config = GatewayConfig.model_validate({"turnstile_site_key": "", "turnstile_secret_key": "  "})

    assert config.turnstile_site_key is None
    assert not config.captcha_required


def test_the_secret_key_never_appears_in_the_configs_text() -> None:
    config = GatewayConfig(turnstile_site_key=SITE_KEY, turnstile_secret_key=SecretStr(SECRET_KEY))

    assert config.captcha_required
    assert SECRET_KEY not in repr(config)
    assert SECRET_KEY not in str(config.model_dump())
