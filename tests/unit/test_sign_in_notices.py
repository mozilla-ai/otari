"""The notice an account's owner is mailed when the ways it signs in change.

The wording and the facts each message carries, and when ``SignInNotices`` sends nothing.
Which routes send which notice is covered end to end in
``tests/integration/test_sign_in_change_notices.py``.
"""

from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch

import pytest

from _mail_support import MAIL_CONFIGURED
from gateway.core.config import GatewayConfig
from gateway.services.identity import SignInChange, SignInChangeDetails, SignInNotices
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
        assert "If this was you, there is nothing more to do." in body
    assert message.subject.startswith(("A ", "Your ", "Password "))


@pytest.mark.parametrize("change", [change for change in SignInChange if change is not SignInChange.PROVIDER_LINKED])
def test_a_change_a_new_password_undoes_says_to_set_one(change: SignInChange) -> None:
    message = render_sign_in_changed_email(change, at=AT, client_ip=None, account_link=LINK, asset_root=None)
    assert "Forgot your password?" in message.text


def test_a_provider_link_names_the_provider_and_does_not_offer_a_new_password_as_the_remedy() -> None:
    """A link survives a password reset and cannot be removed yet, so the advice is what does stop it."""
    message = render_sign_in_changed_email(
        SignInChange.PROVIDER_LINKED,
        at=AT,
        client_ip=None,
        account_link=LINK,
        asset_root=None,
        details=SignInChangeDetails(provider="GitHub"),
    )
    assert message.subject == "A GitHub account was linked to your North Router account"
    assert "with the GitHub account that confirmed your address." in message.text
    assert "secure the GitHub account, and contact your North Router administrator" in message.text
    assert "Forgot your password?" not in message.text
    assert "removed" not in message.text


@pytest.mark.parametrize(
    ("password_removed", "passkeys_removed", "said"),
    [
        (True, True, "your password and passkeys have been removed."),
        (True, False, "your password has been removed."),
        (False, True, "your passkeys have been removed."),
    ],
)
def test_a_provider_link_says_what_it_removed_from_an_unconfirmed_address(
    password_removed: bool, passkeys_removed: bool, said: str
) -> None:
    message = render_sign_in_changed_email(
        SignInChange.PROVIDER_LINKED,
        at=AT,
        client_ip=None,
        account_link=LINK,
        asset_root=None,
        details=SignInChangeDetails(
            provider="Google", password_removed=password_removed, passkeys_removed=passkeys_removed
        ),
    )
    assert f"Because your email address had not been confirmed before, {said}" in message.text
    assert "You have been signed out of existing sessions." in message.text


def test_a_reset_that_removed_passkeys_says_so() -> None:
    """Otherwise the one notice the owner trusts says nothing of a passkey that vanished."""
    kept = render_sign_in_changed_email(
        SignInChange.PASSWORD_RESET, at=AT, client_ip=None, account_link=LINK, asset_root=None
    )
    removed = render_sign_in_changed_email(
        SignInChange.PASSWORD_RESET,
        at=AT,
        client_ip=None,
        account_link=LINK,
        asset_root=None,
        details=SignInChangeDetails(passkeys_removed=True),
    )
    assert "passkeys have also been removed" not in kept.text
    assert (
        "Your passkeys have also been removed, because they were added before your email address was confirmed."
        in removed.text
    )


@pytest.mark.parametrize(
    ("change", "said"),
    [
        (SignInChange.PASSWORD_RESET, "You have been signed out of existing sessions."),
        (SignInChange.PASSWORD_CHANGED, "You have been signed out of other existing sessions."),
        (SignInChange.PASSWORD_TURNED_ON, "You have been signed out of other existing sessions."),
        (SignInChange.PASSWORD_TURNED_OFF, "You have been signed out of other existing sessions."),
    ],
)
def test_a_change_that_ends_sessions_says_which(change: SignInChange, said: str) -> None:
    """A reset ends every session and starts none; the others keep the session that made the change."""
    message = render_sign_in_changed_email(change, at=AT, client_ip=None, account_link=LINK, asset_root=None)
    assert said in message.text


def test_turning_password_sign_in_off_does_not_say_how_the_account_signs_in_now() -> None:
    """A passkey is not the only way left: a linked provider account still signs it in."""
    message = render_sign_in_changed_email(
        SignInChange.PASSWORD_TURNED_OFF, at=AT, client_ip=None, account_link=LINK, asset_root=None
    )
    assert "You can no longer sign in with a password." in message.text
    assert "only with a passkey" not in message.text
    assert "Your personal access tokens have been revoked." in message.text


@pytest.mark.parametrize("change", list(SignInChange))
def test_no_notice_says_its_of_the_account(change: SignInChange) -> None:
    """Said to the owner, "its" sessions or passkeys read as belonging to the password just named."""
    details = SignInChangeDetails(provider="Google", password_removed=True, passkeys_removed=True)
    message = render_sign_in_changed_email(
        change, at=AT, client_ip=None, account_link=LINK, asset_root=None, details=details
    )
    assert "Its " not in message.text
    assert " its " not in message.text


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
        SignInChange.PASSKEY_ADDED,
        at=AT,
        client_ip=None,
        account_link=LINK,
        asset_root=None,
        details=SignInChangeDetails(passkey_name=name),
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


class _Later:
    """Stands in for ``BackgroundTasks``: keeps what it is handed, and runs it only when told."""

    def __init__(self) -> None:
        self.tasks: list[Callable[[], Awaitable[object]]] = []

    def __call__(self, task: Callable[[], Awaitable[object]]) -> None:
        self.tasks.append(task)

    async def run(self) -> None:
        for task in self.tasks:
            await task()


@pytest.mark.asyncio
async def test_a_notice_goes_to_the_account_with_a_link_to_its_page_once_the_request_is_done() -> None:
    mailer = _mailer()
    later = _Later()
    with patch.object(Mailer, "send", new_callable=AsyncMock) as send:
        SignInNotices(mailer, send_later=later).schedule(
            SignInChange.PASSWORD_TURNED_OFF, to="ada@example.com", client_ip="198.51.100.2"
        )
        # Nothing reaches the mail server while the request that made the change is still answering.
        send.assert_not_awaited()
        await later.run()
    send.assert_awaited_once()
    assert send.await_args is not None
    assert send.await_args.kwargs["to"] == "ada@example.com"
    message = send.await_args.kwargs["message"]
    assert mailer.link(ACCOUNT_PAGE) in message.text
    assert "198.51.100.2" in message.text


@pytest.mark.asyncio
async def test_the_time_given_is_the_changes_not_the_sends() -> None:
    later = _Later()
    with patch.object(Mailer, "send", new_callable=AsyncMock) as send:
        with patch("gateway.services.identity._sign_in_notices.datetime") as clock:
            clock.now.return_value = AT
            SignInNotices(_mailer(), send_later=later).schedule(
                SignInChange.PASSWORD_CHANGED, to="ada@example.com", client_ip=None
            )
        await later.run()
    assert send.await_args is not None
    assert "2026-12-02 14:03 UTC" in send.await_args.kwargs["message"].text


@pytest.mark.asyncio
async def test_a_notice_that_cannot_be_rendered_fails_nothing_and_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    """The change has committed by now, so neither scheduling nor sending may raise for it."""
    later = _Later()
    with (
        patch.object(Mailer, "send", new_callable=AsyncMock) as send,
        patch(
            "gateway.services.identity._sign_in_notices.render_sign_in_changed_email",
            side_effect=KeyError("HEADLINE"),
        ),
    ):
        SignInNotices(_mailer(), send_later=later).schedule(
            SignInChange.PASSWORD_CHANGED, to="ada@example.com", client_ip=None
        )
        await later.run()
    send.assert_not_awaited()
    assert "Could not render the password_changed sign-in change notice" in caplog.text


def test_nothing_is_scheduled_for_an_account_with_no_address() -> None:
    later = _Later()
    SignInNotices(_mailer(), send_later=later).schedule(SignInChange.PASSWORD_CHANGED, to=None, client_ip=None)
    assert later.tasks == []


def test_nothing_is_scheduled_where_this_deployment_cannot_deliver_a_link() -> None:
    """A transport without a public address puts a relative link in the message, which is no link at all."""
    later = _Later()
    SignInNotices(_mailer(public_base_url=None), send_later=later).schedule(
        SignInChange.PASSWORD_CHANGED, to="ada@example.com", client_ip=None
    )
    SignInNotices(Mailer(GatewayConfig()), send_later=later).schedule(
        SignInChange.PASSWORD_CHANGED, to="ada@example.com", client_ip=None
    )
    assert later.tasks == []
