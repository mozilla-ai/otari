"""Identifier-safe keys joining tool spans to settlement labels without storing arbitrary names."""

import hashlib

from gateway.types.traces import is_identifier

_DIGEST_PREFIX = "charge-sha256:"


def charge_label_key(label: str) -> str:
    """Keep safe labels readable; digest other labels within a reserved namespace to avoid aliasing."""
    if is_identifier(label) and not label.startswith(_DIGEST_PREFIX):
        return label
    return _DIGEST_PREFIX + hashlib.sha256(label.encode("utf-8")).hexdigest()
