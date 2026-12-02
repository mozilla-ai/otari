"""The notice an account's owner is mailed when the ways it signs in change.

The wording and the facts each message carries, and when ``SignInNotices`` sends nothing.
Which routes send which notice is covered end to end in
``tests/integration/test_sign_in_change_notices.py``.
"""

from datetime import UTC, datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch

import pytest

from _mail_support import MAIL_CONFIGURED
from gateway.core.config import GatewayConfig
from gateway.services.identity import SignInChange, SignInNotices
from gateway.services.identity._sign_in_notices import ACCOUNT_PAGE, render_sign_in_changed_email
from gateway.services.mail import Mailer

AT = datetime(2026, 12, 2, 14, 3, tzinfo=UTC)
LINK = "https://otari.example.com/account"


@pytest.mark.parametrize("change", list(SignInChange))
def test_every_change_says_when_and_from_where_and_links_to_the_account(change: SignInChange) -> None:
    message = render_sign_in_changed_email(change, at=AT, client_ip="203.0.113.7", account_link=LINK, asset_root=None)
    for body in (message.text, message.html):
        assert "2026-12-02 14:03 UTC" in body
        assert "203.0.113.7" in body
        assert LINK in body
        assert "Forgot your password?" in body
    assert message.subject.startswith(("A ", "Your ", "Password "))


def test_the_time_is_given_in_utc_whatever_zone_it_arrives_in() -> None:
    eastern = AT.astimezone(timezone(timedelta(hours=-5)))
    message = render_sign_in_changed_email(
        SignInChange.PASSWORD_CHANGED, at=eastern, client_ip=None, account_link=LINK, asset_root=None
    )
    assert "2026-12-02 14:03 UTC" in message.text


def test_an_unknown_address_is_said_rather_than_left_blank() -> None:
    message = render_sign_in_changed_email(
        SignInChange.PASSWORD_CHANGED, at=AT, client_ip=None, account_link=LINK, asset_root=None
    )
    assert "IP address: Not known" in message.text


def test_a_passkey_is_named_and_its_name_is_escaped_in_html() -> None:
    """The name is free text its owner chose, so it is markup only in the plain-text body."""
    name = '<b>Work "laptop"</b>'
    message = render_sign_in_changed_email(
        SignInChange.PASSKEY_ADDED, at=AT, client_ip=None, account_link=LINK, asset_root=None, passkey_name=name
    )
    assert f'named "{name}"' in message.text
    assert "<b>Work" not in message.html
    assert "&lt;b&gt;Work" in message.html
    assert "laptop" not in message.subject


def test_a_passkey_with_no_name_is_still_described() -> None:
    message = render_sign_in_changed_email(
        SignInChange.PASSKEY_REMOVED, at=AT, client_ip=None, account_link=LINK, asset_root=None
    )
    assert "A passkey was removed from your account." in message.text


def _mailer(**overrides: object) -> Mailer:
    config = GatewayConfig(**{**MAIL_CONFIGURED, "public_base_url": "https://otari.example.com", **overrides})  # type: ignore[arg-type]
    return Mailer(config)


@pytest.mark.asyncio
async def test_a_notice_goes_to_the_account_with_a_link_to_its_page() -> None:
    mailer = _mailer()
    with patch.object(Mailer, "send", new_callable=AsyncMock) as send:
        await SignInNotices(mailer).send(
            SignInChange.PASSWORD_TURNED_OFF, to="ada@example.com", client_ip="198.51.100.2"
        )
    send.assert_awaited_once()
    assert send.await_args is not None
    assert send.await_args.kwargs["to"] == "ada@example.com"
    message = send.await_args.kwargs["message"]
    assert mailer.link(ACCOUNT_PAGE) in message.text
    assert "198.51.100.2" in message.text


@pytest.mark.asyncio
async def test_nothing_is_sent_to_an_account_with_no_address() -> None:
    with patch.object(Mailer, "send", new_callable=AsyncMock) as send:
        await SignInNotices(_mailer()).send(SignInChange.PASSWORD_CHANGED, to=None, client_ip=None)
    send.assert_not_awaited()


@pytest.mark.asyncio
async def test_nothing_is_sent_where_this_deployment_cannot_deliver_a_link() -> None:
    """A transport without a public address puts a relative link in the message, which is no link at all."""
    with patch.object(Mailer, "send", new_callable=AsyncMock) as send:
        await SignInNotices(_mailer(public_base_url=None)).send(
            SignInChange.PASSWORD_CHANGED, to="ada@example.com", client_ip=None
        )
        await SignInNotices(Mailer(GatewayConfig())).send(
            SignInChange.PASSWORD_CHANGED, to="ada@example.com", client_ip=None
        )
    send.assert_not_awaited()
