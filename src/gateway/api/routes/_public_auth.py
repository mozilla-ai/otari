from fastapi import HTTPException, Request, status

from gateway.core.config import GatewayConfig
from gateway.services.inference import client_country
from gateway.services.mail import MailNotConfiguredError
from gateway.types.client_origin import ClientOrigin


def throttle_public_auth(request: Request) -> None:
    """Uses public_auth_rate_limiter, not the failed sign-in budget, so mistyped passwords do not
    lock a person out of the link that would let them in.
    """
    limiter = getattr(request.app.state, "public_auth_rate_limiter", None)
    if limiter is None:
        return
    client_ip = request.client.host if request.client else None
    if client_ip is None:
        return
    limiter.check(client_ip)


def refuse_exhausted_verification_attempts(request: Request) -> None:
    """Without this a held token would let a caller guess the signup password and make the gateway
    run bcrypt at whatever rate it manages.
    """
    limiter = getattr(request.app.state, "verification_failure_rate_limiter", None)
    client_ip = request.client.host if request.client else None
    if limiter is None or client_ip is None:
        return
    limiter.require_room(client_ip)


def count_failed_verification(request: Request) -> None:
    limiter = getattr(request.app.state, "verification_failure_rate_limiter", None)
    client_ip = request.client.host if request.client else None
    if limiter is None or client_ip is None:
        return
    try:
        limiter.check(client_ip)
    except HTTPException:
        # The refusal being counted is the answer this call owes; the 429 is for the next one.
        return


def mail_unavailable(exc: MailNotConfiguredError) -> HTTPException:
    """Not a TenancyError: the central handler renders every 5xx as a generic body, but here the
    caller needs to see the missing settings.
    """
    return HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))


__all__ = [
    "count_failed_verification",
    "mail_unavailable",
    "refuse_exhausted_verification_attempts",
    "throttle_public_auth",
]


def client_origin(request: Request, config: GatewayConfig) -> ClientOrigin:
    client_ip = request.client.host if request.client else None
    country = client_country(
        request.headers, client_ip, header=config.client_country_header, database=config.client_country_database
    )
    return ClientOrigin(client_ip=client_ip, country=country)
