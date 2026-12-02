"""The notice an account's owner gets when the ways it signs in change.

A passkey someone else registers, or a password someone else sets, is a way back in that
outlives the session it was made from, and a password change or reset of a verified account
leaves an added passkey in place. Nothing else tells the owner, so every change to how an
account signs in is mailed to its address, with when it happened and the IP address the
request came from.

A notice is sent after the change has committed, from the request that made it, and never
fails that request: ``Mailer.send`` does not raise, and a send that does not go out is logged
there.
"""

from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Final

from gateway.services.mail import Mailer, MailMessage, render_email

# A page both the bundled dashboard and a separately hosted one serve, which sends a
# signed-out reader to sign in first.
ACCOUNT_PAGE: Final = "/account"

_UNKNOWN_ADDRESS: Final = "Not known"


class SignInChange(StrEnum):
    """A change to how an account signs in that its owner is told about."""

    PASSKEY_ADDED = "passkey_added"
    PASSKEY_REMOVED = "passkey_removed"
    PASSWORD_TURNED_OFF = "password_turned_off"
    PASSWORD_TURNED_ON = "password_turned_on"
    PASSWORD_CHANGED = "password_changed"
    PASSWORD_RESET = "password_reset"


@dataclass(frozen=True)
class _Wording:
    subject: str
    headline: str
    summary: str


def _wording(change: SignInChange, passkey_name: str | None) -> _Wording:
    named = f' named "{passkey_name}"' if passkey_name else ""
    match change:
        case SignInChange.PASSKEY_ADDED:
            return _Wording(
                "A passkey was added to your Otari account",
                "A passkey was added",
                f"A passkey{named} was added to your account. It can now be used to sign in as you.",
            )
        case SignInChange.PASSKEY_REMOVED:
            return _Wording(
                "A passkey was removed from your Otari account",
                "A passkey was removed",
                f"A passkey{named} was removed from your account. It can no longer be used to sign in.",
            )
        case SignInChange.PASSWORD_TURNED_OFF:
            return _Wording(
                "Password sign-in was turned off for your Otari account",
                "Password sign-in was turned off",
                "Your account no longer signs in with a password, only with a passkey. Its other "
                "signed-in sessions and its personal access tokens were ended.",
            )
        case SignInChange.PASSWORD_TURNED_ON:
            return _Wording(
                "A password was added to your Otari account",
                "A password was added",
                "Your account can now sign in with a password as well. Its other signed-in sessions were ended.",
            )
        case SignInChange.PASSWORD_CHANGED:
            return _Wording(
                "Your Otari password was changed",
                "Your password was changed",
                "The password for your account was changed. Its other signed-in sessions were ended.",
            )
        case SignInChange.PASSWORD_RESET:
            return _Wording(
                "Your Otari password was reset",
                "Your password was reset",
                "The password for your account was set with a password reset link. Its other signed-in "
                "sessions were ended.",
            )


def render_sign_in_changed_email(
    change: SignInChange,
    *,
    at: datetime,
    client_ip: str | None,
    account_link: str,
    asset_root: str | None,
    passkey_name: str | None = None,
) -> MailMessage:
    """Render the notice for one change.

    ``client_ip`` is the address the request came from as this deployment sees it, which is a
    proxy's own unless ``forwarded_allow_ips`` trusts that proxy. ``passkey_name`` is the
    passkey's label, free text its owner chose; the renderer escapes it in the HTML body.
    """
    wording = _wording(change, passkey_name)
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
        },
    )


class SignInNotices:
    """Mails an account's owner each change to how it signs in."""

    def __init__(self, mailer: Mailer) -> None:
        self._mailer = mailer

    async def send(
        self,
        change: SignInChange,
        *,
        to: str | None,
        client_ip: str | None,
        passkey_name: str | None = None,
    ) -> None:
        """Mail the notice for ``change`` to ``to``, the account's address.

        Nothing is sent to an account with no address, or where this deployment cannot deliver
        a link: the notice's one action is a link back to the account page.
        """
        if to is None or not self._mailer.can_deliver_links:
            return
        await self._mailer.send(
            to=to,
            message=render_sign_in_changed_email(
                change,
                at=datetime.now(UTC),
                client_ip=client_ip,
                account_link=self._mailer.link(ACCOUNT_PAGE),
                asset_root=self._mailer.asset_root,
                passkey_name=passkey_name,
            ),
        )


__all__ = ["SignInChange", "SignInNotices", "render_sign_in_changed_email"]
