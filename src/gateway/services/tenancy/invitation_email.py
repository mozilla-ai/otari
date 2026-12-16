from gateway.core.tokens import format_expiry
from gateway.services.mail import MailMessage, render_email


def _article_for(role: str) -> str:
    return "an" if role[:1].lower() in "aeiou" else "a"


def _inviter(name: str | None, email: str | None) -> str:
    if name and email:
        return f"{name} ({email})"
    return name or email or "An organization admin"


def render_invitation_email(
    *,
    organization_name: str,
    inviter_name: str | None,
    inviter_email: str | None,
    role: str,
    accept_link: str,
    expiry_hours: int,
    asset_root: str | None,
) -> MailMessage:
    return render_email(
        "invitation",
        subject="You're invited to join {{ORGANIZATION_NAME}} on Otari",
        preheader="{{INVITER}} invited you as {{ROLE_ARTICLE}} {{ROLE}}. The invitation expires in {{VALID_DAYS}}.",
        asset_root=asset_root,
        values={
            "ORGANIZATION_NAME": organization_name,
            "INVITER": _inviter(inviter_name, inviter_email),
            "ROLE": role,
            "ROLE_ARTICLE": _article_for(role),
            "ACCEPT_LINK": accept_link,
            "VALID_DAYS": format_expiry(expiry_hours),
        },
    )


__all__ = ["render_invitation_email"]
