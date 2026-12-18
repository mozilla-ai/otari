import hashlib

from gateway.types.traces import is_identifier

_DIGEST_PREFIX = "charge-sha256:"


def charge_label_key(label: str) -> str:
    """Safe labels stay readable; other labels are digested in a reserved namespace to avoid
    aliasing.
    """
    if is_identifier(label) and not label.startswith(_DIGEST_PREFIX):
        return label
    return _DIGEST_PREFIX + hashlib.sha256(label.encode("utf-8")).hexdigest()
