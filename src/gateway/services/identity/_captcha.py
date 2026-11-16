"""Checking a Cloudflare Turnstile token before a public auth route does any work.

Off unless the deployment sets ``turnstile_secret_key`` (with its site key). On,
each token is sent once to Cloudflare's siteverify endpoint, which spends it, so
a token is never retried. The client's address is not sent: behind a proxy the
gateway does not know it reliably, and Cloudflare does not need it.
"""

import asyncio
from enum import StrEnum

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

from gateway.exceptions.identity_exceptions import CaptchaFailedError, CaptchaUnavailableError
from gateway.log_config import logger

SITEVERIFY_URL = "https://challenges.cloudflare.com/turnstile/v0/siteverify"
# A visitor is waiting on the answer, so this is short; the whole exchange is bounded at twice it.
TIMEOUT_SECONDS = 5.0
# A siteverify reply is a few hundred bytes. Anything longer is not one.
MAX_REPLY_BYTES = 64 * 1024

# Error codes that blame this deployment's secret rather than the visitor's token.
_SECRET_REFUSED = frozenset({"missing-input-secret", "invalid-input-secret"})
# Cloudflare's own failure, which it says to retry.
_CLOUDFLARE_FAILED = frozenset({"internal-error"})


class CaptchaAction(StrEnum):
    """The action each widget declares, and the one its token must come back with."""

    SIGNUP = "signup"
    RESEND_VERIFICATION = "resend_verification"


class _SiteverifyReply(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    success: bool
    error_codes: list[str] = Field(default_factory=list, alias="error-codes")
    # Absent from the replies Cloudflare's test secret keys give.
    action: str | None = None


class CaptchaVerifier:
    """Requires a Turnstile token on a public auth request, where the deployment configured one.

    ``verify`` returns when the request may go on, and raises otherwise:
    ``CaptchaFailedError`` (400) for anything the visitor can fix by solving the
    widget again, and ``CaptchaUnavailableError`` (503) when the token could not be
    checked. That second case fails closed.
    """

    def __init__(self, *, secret_key: SecretStr | None, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._secret_key = secret_key
        self._transport = transport

    @property
    def required(self) -> bool:
        """Whether a request needs a token at all."""
        return self._secret_key is not None

    async def verify(self, token: str | None, *, action: CaptchaAction) -> None:
        """Check ``token`` for ``action``, or do nothing where no captcha is configured.

        Raises:
            CaptchaFailedError: no token, or one Cloudflare refused or issued for another action.
            CaptchaUnavailableError: Cloudflare could not be reached, failed, or refused this deployment's secret.
        """
        if self._secret_key is None:
            return
        if not token:
            raise CaptchaFailedError
        reply = await self._siteverify(self._secret_key, token)
        if reply.success:
            if reply.action is not None and reply.action != action:
                logger.info("Turnstile token was issued for another action than %s", action.value)
                raise CaptchaFailedError
            return
        codes = set(reply.error_codes)
        if codes & _SECRET_REFUSED:
            logger.error("Cloudflare Turnstile refused this deployment's turnstile_secret_key: %s", sorted(codes))
            raise CaptchaUnavailableError
        if codes & _CLOUDFLARE_FAILED:
            logger.warning("Cloudflare Turnstile could not check a token: %s", sorted(codes))
            raise CaptchaUnavailableError
        raise CaptchaFailedError

    async def _siteverify(self, secret_key: SecretStr, token: str) -> _SiteverifyReply:
        """Ask Cloudflare about ``token``, once. Nothing logged here carries the token or the secret."""
        form = {"secret": secret_key.get_secret_value(), "response": token}
        try:
            async with (
                # httpx's timeout bounds each read; this bounds the whole exchange, a reply trickled in included.
                asyncio.timeout(TIMEOUT_SECONDS * 2),
                httpx.AsyncClient(
                    timeout=TIMEOUT_SECONDS, follow_redirects=False, trust_env=False, transport=self._transport
                ) as client,
                client.stream("POST", SITEVERIFY_URL, data=form) as response,
            ):
                if response.status_code != httpx.codes.OK:
                    logger.warning("Cloudflare Turnstile siteverify answered %s", response.status_code)
                    raise CaptchaUnavailableError
                body = b""
                async for chunk in response.aiter_bytes():
                    body += chunk
                    if len(body) > MAX_REPLY_BYTES:
                        logger.warning("Cloudflare Turnstile siteverify reply was too large")
                        raise CaptchaUnavailableError
        except (httpx.HTTPError, TimeoutError) as exc:
            logger.warning("Cloudflare Turnstile siteverify could not be reached: %s", type(exc).__name__)
            raise CaptchaUnavailableError from None
        try:
            return _SiteverifyReply.model_validate_json(body)
        except ValidationError:
            logger.warning("Cloudflare Turnstile siteverify reply was not understood")
            raise CaptchaUnavailableError from None
