"""Modeling no transport as ``None`` lets a surface ask whether mail exists before offering an
affordance that depends on it.
"""

import smtplib
import ssl
from datetime import UTC, datetime
from email.charset import Charset
from email.errors import MessageError
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import format_datetime, formataddr, make_msgid, parseaddr
from typing import Protocol

from gateway.core.addresses import normalized_address
from gateway.core.config import GatewayConfig
from gateway.services.mail.message import MailDeliveryError, MailEnvelope

# Every SMTP step is bounded by this, so a black-holed host costs one worker thread this long and
# not indefinitely.
SMTP_TIMEOUT_SECONDS = 10


def sanitize_header_value(value: str) -> str:
    """Strip CR/LF so a value cannot inject or malform an email header; shared with ``render_email``
    since the risk is the same for any header.
    """
    return value.replace("\r", " ").replace("\n", " ")


def _is_sent_as_given(address: str) -> bool:
    return normalized_address(address) == address.lower() and parseaddr(address) == ("", address)


def redact_email(email: str) -> str:
    if not _is_sent_as_given(email):
        return "***"
    local, _, domain = email.partition("@")
    return f"{local[:1]}***@{domain}"


def _from_header(name: str, address: str) -> str:
    """formataddr quotes a name holding "@" or "." but leaves an ASCII name holding "=?" as is,
    which a client would decode as an encoded word.
    """
    if "=?" in name:
        # Raises for a non-ASCII address, as formataddr does; the SMTP transport reports that
        # UnicodeError as a delivery failure.
        address.encode("ascii")
        return f"{Charset('utf-8').header_encode(name)} <{address}>"
    return formataddr((name, address))


def build_mime(envelope: MailEnvelope) -> MIMEMultipart:
    message = MIMEMultipart("alternative")
    subject = sanitize_header_value(envelope.message.subject)
    # A subject that holds "=?" is encoded, because a mail client would decode it as an encoded word.
    message["Subject"] = Charset("utf-8").header_encode(subject) if "=?" in subject else subject
    # A stray CR/LF in ``sender_name`` would raise HeaderParseError on every send, with one warning
    # that never points at the From name.
    message["From"] = _from_header(
        sanitize_header_value(envelope.sender_name), sanitize_header_value(envelope.sender_email)
    )
    message["To"] = sanitize_header_value(envelope.to)
    if envelope.reply_to:
        message["Reply-To"] = sanitize_header_value(envelope.reply_to)
    # Relays score mail without these as spam. A malformed sender falls back to the host's domain.
    message["Date"] = format_datetime(datetime.now(UTC))
    sender = normalized_address(parseaddr(sanitize_header_value(envelope.sender_email))[1])
    message["Message-ID"] = make_msgid(domain=sender.rpartition("@")[2] if sender else None)
    # Plain text first, then HTML: per RFC 2046 a client renders the last alternative it
    # understands.
    message.attach(MIMEText(envelope.message.text, "plain"))
    message.attach(MIMEText(envelope.message.html, "html"))
    return message


_REFUSED_STEPS: tuple[tuple[type[smtplib.SMTPResponseException], str], ...] = (
    (smtplib.SMTPAuthenticationError, "the sign-in"),
    (smtplib.SMTPConnectError, "the connection"),
    (smtplib.SMTPDataError, "the message"),
    (smtplib.SMTPHeloError, "the greeting"),
    (smtplib.SMTPSenderRefused, "the sender"),
)


def _failure_reason(exc: Exception) -> str:
    if isinstance(exc, smtplib.SMTPRecipientsRefused):
        codes = sorted({code for code, _reply in exc.recipients.values()})
        return f"The email server refused the recipient ({', '.join(map(str, codes))})."
    if isinstance(exc, smtplib.SMTPResponseException):
        step = next((step for kind, step in _REFUSED_STEPS if isinstance(exc, kind)), "the request")
        return f"The email server refused {step} ({exc.smtp_code})."
    if isinstance(exc, smtplib.SMTPNotSupportedError):
        return f"The email server lacks a feature this send needs: {exc}"
    if isinstance(exc, smtplib.SMTPServerDisconnected):
        return "The email server closed the connection."
    if isinstance(exc, smtplib.SMTPException):
        return "The email server could not complete the send."
    if isinstance(exc, OSError):
        detail = str(exc)
        return f"The connection to the email server failed: {detail}" if detail else "The email server did not answer."
    return "The message could not be prepared for sending."


class MailTransport(Protocol):
    """``deliver`` is synchronous and may block; the mailer off-loads it to a thread, and it raises
    ``MailDeliveryError`` rather than returning a status.
    """

    name: str

    def deliver(self, envelope: MailEnvelope) -> None: ...


class SmtpTransport:
    name = "smtp"

    def __init__(self, *, host: str, port: int, use_tls: bool, user: str | None, password: str | None) -> None:
        self._host = host
        self._port = port
        self._use_tls = use_tls
        self._user = user
        self._password = password

    def deliver(self, envelope: MailEnvelope) -> None:
        if not _is_sent_as_given(envelope.to):
            raise MailDeliveryError("The recipient is not a plain email address.")
        if envelope.reply_to and not _is_sent_as_given(envelope.reply_to):
            raise MailDeliveryError("The reply address is not a plain email address.")
        try:
            with smtplib.SMTP(self._host, self._port, timeout=SMTP_TIMEOUT_SECONDS) as client:
                if self._use_tls:
                    # ``smtplib.starttls()`` with no context skips certificate and hostname
                    # verification, so STARTTLS needs ``ssl.create_default_context()``.
                    client.starttls(context=ssl.create_default_context())
                if self._user and self._password:
                    client.login(self._user, self._password)
                # ``as_string()`` is where a malformed header raises, and the sender is sanitized
                # because smtplib raises ValueError for a newline in MAIL FROM.
                client.sendmail(
                    sanitize_header_value(envelope.sender_email),
                    [envelope.to],
                    build_mime(envelope).as_string(),
                )
        # ValueError is how smtplib refuses a newline in an address; this method raises
        # MailDeliveryError or nothing.
        except (OSError, smtplib.SMTPException, MessageError, UnicodeError, ValueError) as exc:
            raise MailDeliveryError(_failure_reason(exc)) from exc


def select_transport(config: GatewayConfig) -> MailTransport | None:
    """``config.mail_transport`` is validated at load, so an explicit ``smtp`` cannot reach here
    without the settings it needs.
    """
    if config.effective_mail_transport == "smtp" and config.smtp_host and config.mail_from_email:
        return SmtpTransport(
            host=config.smtp_host,
            port=config.smtp_port,
            use_tls=config.smtp_tls,
            user=config.smtp_user,
            password=config.smtp_password,
        )
    return None


__all__ = [
    "SMTP_TIMEOUT_SECONDS",
    "MailTransport",
    "SmtpTransport",
    "build_mime",
    "normalized_address",
    "redact_email",
    "sanitize_header_value",
    "select_transport",
]
