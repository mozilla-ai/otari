"""The notice an account's owner gets when the ways it signs in change.

A passkey someone else registers, a password someone else sets, or a provider account someone
else links is a way back in that outlives the session it was made from, and a password change or
reset of a verified account leaves an added passkey or link in place. Nothing else tells the
owner, so every change to how an account signs in is mailed to its address, with when it
happened and the IP address the request came from.

A notice is timed when the change has committed, and rendered and sent once the response is on
its way, so a slow mail server never holds up the request that made the change. It never fails
that request: nothing about it runs in the request but the scheduling, ``Mailer.send`` does not
raise, and a send that does not go out, or a notice that does not render, is logged.
"""

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Final

from gateway.services.mail import Mailer, MailMessage, render_email

logger = logging.getLogger(__name__)

# A page both the bundled dashboard and a separately hosted one serve, which sends a
# signed-out reader to sign in first.
ACCOUNT_PAGE: Final = "/account"

_UNKNOWN_ADDRESS: Final = "Not known"

_RESET_ADVICE: Final = (
    "If this was you, there is nothing more to do. If it wasn't, someone else may be able to sign in as you: "
    'choose "Forgot your password?" on the sign-in page to set a new password, then remove any passkey you '
    "don't recognize from Account settings."
)

# Hands a coroutine function to whatever runs it after the response, as ``BackgroundTasks.add_task`` does.
SendLater = Callable[[Callable[[], Awaitable[object]]], object]


class SignInChange(StrEnum):
    """A change to how an account signs in that its owner is told about."""

    PASSKEY_ADDED = "passkey_added"
    PASSKEY_REMOVED = "passkey_removed"
    PASSWORD_TURNED_OFF = "password_turned_off"
    PASSWORD_TURNED_ON = "password_turned_on"
    PASSWORD_CHANGED = "password_changed"
    PASSWORD_RESET = "password_reset"
    PROVIDER_LINKED = "provider_linked"


@dataclass(frozen=True, kw_only=True)
class SignInChangeDetails:
    """What a notice says beyond the kind of change.

    ``passkey_name`` names the passkey added or removed. ``provider`` is the label of the provider a
    link was made to. ``password_removed`` and ``passkeys_removed`` say what the change took away
    with it, which a reset or a link does where the address had not been confirmed.
    """

    passkey_name: str | None = None
    provider: str | None = None
    password_removed: bool = False
    passkeys_removed: bool = False


@dataclass(frozen=True)
class _Wording:
    subject: str
    headline: str
    summary: str
    advice: str = _RESET_ADVICE


def _wording(change: SignInChange, details: SignInChangeDetails) -> _Wording:
    named = f' named "{details.passkey_name}"' if details.passkey_name else ""
    match change:
        case SignInChange.PASSKEY_ADDED:
            return _Wording(
                "A passkey was added to your North Router account",
                "A passkey was added",
                f"A passkey{named} was added to your account. It can now be used to sign in as you.",
            )
        case SignInChange.PASSKEY_REMOVED:
            return _Wording(
                "A passkey was removed from your North Router account",
                "A passkey was removed",
                f"A passkey{named} was removed from your account. It can no longer be used to sign in.",
            )
        case SignInChange.PASSWORD_TURNED_OFF:
            return _Wording(
                "Password sign-in was turned off for your North Router account",
                "Password sign-in was turned off",
                "You can no longer sign in with a password. You have been signed out of other existing sessions. "
                "Your personal access tokens have been revoked.",
            )
        case SignInChange.PASSWORD_TURNED_ON:
            return _Wording(
                "A password was added to your North Router account",
                "A password was added",
                "You can now sign in with a password as well. You have been signed out of other existing sessions.",
            )
        case SignInChange.PASSWORD_CHANGED:
            return _Wording(
                "Your North Router password was changed",
                "Your password was changed",
                "Your password was changed. You have been signed out of other existing sessions.",
            )
        case SignInChange.PASSWORD_RESET:
            passkeys = (
                " Your passkeys have also been removed, because they were added before your email address was "
                "confirmed. You can add them again from Account settings."
                if details.passkeys_removed
                else ""
            )
            return _Wording(
                "Your North Router password was reset",
                "Your password was reset",
                "Your password was reset with a password reset link. You have been signed out of existing "
                f"sessions.{passkeys}",
            )
        case SignInChange.PROVIDER_LINKED:
            return _provider_linked(details.provider or "another provider", details)


def _provider_linked(provider: str, details: SignInChangeDetails) -> _Wording:
    """A link cannot be removed yet, so the advice says what does stop whoever holds the provider account."""
    removed = " and ".join(
        what for what, gone in (("password", details.password_removed), ("passkeys", details.passkeys_removed)) if gone
    )
    taken = (
        f" Because your email address had not been confirmed before, your {removed} "
        f"{'have' if details.passkeys_removed else 'has'} been removed. You have been signed out of existing sessions."
        if removed
        else ""
    )
    return _Wording(
        f"A {provider} account was linked to your North Router account",
        f"A {provider} account was linked",
        f"Your account can now be signed in to with the {provider} account that confirmed your address.{taken}",
        advice=(
            "If this was you, there is nothing more to do. If it wasn't, whoever holds that "
            f"{provider} account can sign in as you, and a new password does not stop them: secure the "
            f"{provider} account, and contact your North Router administrator."
        ),
    )


def render_sign_in_changed_email(
    change: SignInChange,
    *,
    at: datetime,
    client_ip: str | None,
    account_link: str,
    asset_root: str | None,
    details: SignInChangeDetails | None = None,
) -> MailMessage:
    """Render the notice for one change.

    ``client_ip`` is the address the request came from as this deployment sees it, which is a
    proxy's own unless ``forwarded_allow_ips`` trusts that proxy. A passkey's name in ``details``
    is free text its owner chose; the renderer escapes it in the HTML body.
    """
    wording = _wording(change, details or SignInChangeDetails())
    return render_email(
        "sign_in_changed",
        subject=wording.subject,
        preheader="{{SUMMARY}}",
        asset_root=asset_root,
        values={
            "HEADLINE": wording.headline,
            "SUMMARY": wording.summary,
            "WHEN": at.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC"),
            "IP_ADDRESS": client_ip or _UNKNOWN_ADDRESS,
            "ACCOUNT_LINK": account_link,
            "ADVICE": wording.advice,
        },
    )


class SignInNotices:
    """Mails an account's owner each change to how it signs in, once the response is on its way."""

    def __init__(self, mailer: Mailer, *, send_later: SendLater) -> None:
        self._mailer = mailer
        self._send_later = send_later

    def schedule(
        self,
        change: SignInChange,
        *,
        to: str | None,
        client_ip: str | None,
        details: SignInChangeDetails | None = None,
    ) -> None:
        """Hand ``send_later`` the notice of ``change`` to ``to``, the account's address.

        The time is taken here, so the notice gives the change's rather than the send's. It is
        rendered with the send, so a notice that cannot be rendered fails no request: it is
        logged, like a send that does not go out. Nothing is sent to an account with no address,
        or where this deployment cannot deliver a link: the notice's one action is a link back to
        the account page.
        """
        if to is None or not self._mailer.can_deliver_links:
            return
        mailer = self._mailer
        at = datetime.now(UTC)

        async def deliver() -> None:
            try:
                message = render_sign_in_changed_email(
                    change,
                    at=at,
                    client_ip=client_ip,
                    account_link=mailer.link(ACCOUNT_PAGE),
                    asset_root=mailer.asset_root,
                    details=details,
                )
            except Exception:
                logger.exception("Could not render the %s sign-in change notice", change.value)
                return
            await mailer.send(to=to, message=message)

        self._send_later(deliver)


__all__ = ["SignInChange", "SignInChangeDetails", "SignInNotices", "render_sign_in_changed_email"]
