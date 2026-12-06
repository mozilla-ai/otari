"""The copy of the messages a password reset or signup request sends.

The mechanics (layout, escaping, header sanitization, the one-pass fill) belong
to ``services.mail``; what lives here is each message's own values and the
wording around them, the same split ``invitation_email`` makes for its message.
"""

from collections.abc import Collection

from gateway.core.tokens import format_expiry
from gateway.services.mail import MailMessage, render_email


def render_password_reset_email(
    *, reset_link: str, expiry_hours: int, asset_root: str | None, sign_in_hint: str | None = None
) -> MailMessage:
    """Render the password-reset message for one recipient.

    ``sign_in_hint`` says how an account with no password signs in (``passwordless_sign_in_hint``),
    so somebody who forgot how they sign in is not led to add a password they do not need.
    """
    values = {"RESET_LINK": reset_link, "VALID_PERIOD": format_expiry(expiry_hours)}
    if sign_in_hint is not None:
        values["SIGN_IN_HINT"] = sign_in_hint
    return render_email(
        "password_reset" if sign_in_hint is None else "password_reset_with_hint",
        subject="Set or reset your North Router password",
        preheader="The link expires in {{VALID_PERIOD}} and can only be used once.",
        asset_root=asset_root,
        values=values,
    )


def passwordless_sign_in_hint(providers: Collection[str], *, passkey: bool) -> str | None:
    """How an account with no password signs in, in the account-exists notice's words.

    ``providers`` are labels for a reader, every one the account can still sign in through; several
    are named together. None where the account holds neither a provider nor a passkey that still
    signs it in, because a hint would then point at a way in that is not there.
    """
    labels = sorted(set(providers))
    if labels:
        return _provider_hint(_either(labels))
    if passkey:
        return _NO_PROVIDER_HINT
    return None


_PASSWORD_HINT = (
    'Sign in with your password. If you have forgotten it, choose "Forgot your password?" on the '
    "sign-in page to get a link that sets a new one."
)
_NO_PROVIDER_HINT = (
    "This account has no password. Sign in the way you did before, with a provider or a passkey; once "
    "signed in, you can add a password from Account settings."
)


def _provider_hint(provider: str) -> str:
    return (
        f"This account signs in with {provider} and has no password. Sign in with {provider}; once signed "
        "in, you can add a password from Account settings."
    )


def _either(labels: list[str]) -> str:
    """``GitHub``, ``GitHub or Google``, ``company sign-in, GitHub or Google``."""
    if len(labels) == 1:
        return labels[0]
    return f"{', '.join(labels[:-1])} or {labels[-1]}"


def render_account_exists_email(
    *, sign_in_link: str, has_password: bool, provider: str | None, asset_root: str | None
) -> MailMessage:
    """Render the notice that the address already has an account, saying how it signs in.

    ``provider`` is the label of the provider the account signs in with, or ``None`` when that is not known.
    """
    if has_password:
        hint = _PASSWORD_HINT
    elif provider is not None:
        hint = _provider_hint(provider)
    else:
        hint = _NO_PROVIDER_HINT
    return render_email(
        "account_exists",
        subject="You already have a North Router account",
        values={"SIGN_IN_HINT": hint, "SIGN_IN_LINK": sign_in_link},
        preheader="This address already has a North Router account, so nothing was changed.",
        asset_root=asset_root,
    )


__all__ = ["passwordless_sign_in_hint", "render_account_exists_email", "render_password_reset_email"]
