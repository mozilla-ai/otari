import asyncio
from enum import StrEnum

from gateway.core.config import GatewayConfig
from gateway.log_config import logger
from gateway.services.mail.message import (
    MailDelivery,
    MailDeliveryError,
    MailEnvelope,
    MailMessage,
    MailNotConfiguredError,
)
from gateway.services.mail.templates import render_email
from gateway.services.mail.transports import redact_email, select_transport


class MailReadiness(StrEnum):
    """Whether this deployment is configured to put a link into somebody's inbox.

    The members are exclusive and cover every deployment.
    ``none`` means no message is sent at all.
    ``delivers`` means a message is sent to the address it names, which is what the
    configuration permits rather than what a mail server went on to do with it.
    Whether a send succeeds is :meth:`Mailer.send`'s answer, once.

    NOTE: An operator confirms a real end-to-end delivery through the mail test
    surface. This value never stands for a send that has been tried.
    """

    NONE = "none"
    DELIVERS = "delivers"


class Mailer:
    """Constructed per use from the live config, so a transport follows the settings in force at
    send time.
    """

    def __init__(self, config: GatewayConfig) -> None:
        self._config = config
        self._transport = select_transport(config)

    @property
    def transport_name(self) -> str:
        return self._transport.name if self._transport else "none"

    @property
    def is_configured(self) -> bool:
        """Delegated rather than recomputed from ``self._transport``, so two readers cannot drift on
        one answer.
        """
        return self._config.mail_enabled

    @property
    def can_deliver_links(self) -> bool:
        """Every control-plane message puts an absolute URL into someone's inbox, and a relative
        link there means nothing.
        """
        return self._config.mail_ready

    @property
    def readiness(self) -> MailReadiness:
        return MailReadiness.DELIVERS if self.can_deliver_links else MailReadiness.NONE

    @property
    def missing_settings(self) -> tuple[str, ...]:
        return self._config.missing_mail_settings

    def require_can_deliver(self) -> None:
        """Creating an invitation must not call this, because that flow hands its link back and
        works without mail.
        """
        if not self.can_deliver_links:
            raise MailNotConfiguredError(self.missing_settings)

    def link(self, path: str) -> str:
        """A relative link is still fine to hand an operator, and worthless only in an email, so
        ``can_deliver_links`` gates a send.
        """
        return self._config.ui_link(path)

    @property
    def asset_root(self) -> str | None:
        return self._config.effective_ui_base_url.partition("?")[0].rstrip("/") or None

    async def send(
        self, *, to: str, message: MailMessage, reply_to: str | None = None, sender_name: str | None = None
    ) -> MailDelivery:
        """A mail failure must not fail the request that triggered it; the reason is logged with the
        recipient redacted and returned for operator surfaces.
        """
        transport = self._transport
        # A transport is only built where the sender is set, so one of the two being absent is not
        # reachable.
        sender_email = self._config.mail_from_email
        if transport is None or sender_email is None:
            logger.info("Mail is not configured; skipping send to %s", redact_email(to))
            return MailDelivery(delivered=False, transport="none", reason="Mail is not configured on this deployment.")

        envelope = MailEnvelope(
            to=to,
            sender_email=sender_email,
            sender_name=sender_name or self._config.mail_from_name,
            message=message,
            reply_to=reply_to,
        )
        try:
            # ``deliver()`` is synchronous socket I/O with SMTP timeouts, so calling it directly
            # would stall the whole event loop; it is off-loaded.
            await asyncio.to_thread(transport.deliver, envelope)
        except MailDeliveryError as exc:
            logger.warning("Failed to send mail to %s via %s: %s", redact_email(to), transport.name, exc)
            return MailDelivery(delivered=False, transport=transport.name, reason=str(exc))
        return MailDelivery(delivered=True, transport=transport.name)

    async def send_template(
        self, template: str, *, to: str, subject: str, values: dict[str, str], preheader: str = ""
    ) -> MailDelivery:
        """A missing template or unsupplied placeholder raises ``MailTemplateError`` rather than a
        delivery failure, since it is a bug, not mail configuration.
        """
        message = render_email(
            template, subject=subject, values=values, preheader=preheader, asset_root=self.asset_root
        )
        return await self.send(to=to, message=message)


__all__ = ["Mailer"]
