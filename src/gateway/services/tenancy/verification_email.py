from gateway.core.tokens import format_expiry
from gateway.services.mail import MailMessage, render_email


def render_verification_email(*, verify_link: str, expiry_hours: int, asset_root: str | None) -> MailMessage:
    return render_email(
        "verify_email",
        subject="Verify your email for Otari",
        preheader="Confirm this address to finish signing in. The link expires in {{VALID_PERIOD}}.",
        asset_root=asset_root,
        values={
            "VERIFY_LINK": verify_link,
            "VALID_PERIOD": format_expiry(expiry_hours),
        },
    )


__all__ = ["render_verification_email"]
