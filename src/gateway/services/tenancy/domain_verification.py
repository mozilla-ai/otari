"""Uses ``dns.asyncresolver`` because the blocking resolver would hold the event loop for the full
timeout.
"""

import dns.asyncresolver
import dns.exception

from gateway.log_config import logger

_RESOLVE_TIMEOUT_SECONDS = 5.0


async def resolve_txt_records(domain: str) -> list[str]:
    """A TXT record over 255 bytes arrives as fragments and is joined back. Every failure returns an
    empty list, and the reason is logged.
    """
    resolver = dns.asyncresolver.Resolver()
    resolver.timeout = _RESOLVE_TIMEOUT_SECONDS
    resolver.lifetime = _RESOLVE_TIMEOUT_SECONDS
    try:
        answers = await resolver.resolve(domain, "TXT")
    except dns.exception.DNSException as exc:
        logger.info("TXT lookup for %s found no usable answer: %s", domain, exc)
        return []
    return ["".join(part.decode("utf-8", "replace") for part in answer.strings) for answer in answers]


__all__ = ["resolve_txt_records"]
