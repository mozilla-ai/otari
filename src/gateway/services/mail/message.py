from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MailMessage:
    """The recipient is the mailer's argument, so one rendered message can go to several addresses."""

    subject: str
    html: str
    text: str


@dataclass(frozen=True, slots=True)
class MailEnvelope:
    to: str
    sender_email: str
    sender_name: str
    message: MailMessage
    reply_to: str | None = None


@dataclass(frozen=True, slots=True)
class MailDelivery:
    """``reason`` is for the operator, not the recipient, and is surfaced only on the master-key
    mail-test endpoint, never on a public error path.
    """

    delivered: bool
    transport: str
    reason: str | None = None


class MailDeliveryError(Exception):
    """Raised by a transport and caught by the mailer, the one place that turns a delivery failure
    into a ``MailDelivery``.
    """


class MailNotConfiguredError(Exception):
    """The API layer renders this as a 503; a surface with a fallback never raises it."""

    def __init__(self, missing: tuple[str, ...]) -> None:
        self.missing = missing
        detail = ", ".join(missing) if missing else "mail_transport"
        super().__init__(f"Outgoing mail is not configured on this deployment (missing: {detail}).")


__all__ = [
    "MailDelivery",
    "MailDeliveryError",
    "MailEnvelope",
    "MailMessage",
    "MailNotConfiguredError",
]
