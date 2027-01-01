"""Lives in core because config validates the from-address and services.mail imports core.config, so
the other direction would cycle.
"""

import idna

_ENCODED_WORD = "=?"
_NOT_IN_A_PLAIN_ADDRESS = frozenset(' "(),:;<>[\\]')


# Every check stays linear in the text length, so the domain shape is checked without a backtracking
# regex.
def normalized_address(value: str) -> str | None:
    """Its local part is ASCII because the SMTP transport does not request SMTPUTF8 (RFC 6531)."""
    candidate = value.strip()
    # Checked before lower-casing, which turns a character such as the Kelvin sign (U+212A) into ASCII "k".
    if not candidate.partition("@")[0].isascii():
        return None
    candidate = candidate.lower()
    if not candidate.isprintable() or not _NOT_IN_A_PLAIN_ADDRESS.isdisjoint(candidate) or _ENCODED_WORD in candidate:
        return None
    local, at, domain = candidate.partition("@")
    if not local or not at or "@" in domain or "." not in domain[1:-1]:
        return None
    # An empty label ("example.com.", "a..b") is refused because a mail server will not take one.
    if "" in domain.split("."):
        return None
    if not domain.isascii():
        # IDNA2008, as in core.email_domains, so one mailbox has one stored spelling. A domain the library
        # refuses is kept as written: this normalizer leans permissive.
        try:
            domain = idna.encode(domain, uts46=True, transitional=False).decode("ascii")
        except (idna.IDNAError, UnicodeError):
            return candidate
        # The mapping turns a full stop such as U+3002 into ".", which can leave an empty label.
        if "" in domain.split("."):
            return None
        return f"{local}@{domain}"
    return candidate


# "İ" (U+0130) lower-cases to two codepoints, so the length is checked after normalization.
MAX_STORED_ADDRESS_LENGTH = 255


def stored_address(value: str) -> str | None:
    candidate = normalized_address(value)
    if candidate is None or len(candidate) > MAX_STORED_ADDRESS_LENGTH:
        return None
    return candidate


def same_address(first: str, second: str) -> bool:
    normalized = normalized_address(first)
    return normalized is not None and normalized_address(second) == normalized


__all__ = ["MAX_STORED_ADDRESS_LENGTH", "normalized_address", "same_address", "stored_address"]
