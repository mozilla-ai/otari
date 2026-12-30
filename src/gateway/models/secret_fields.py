"""Masking only keeps a decrypted value off the wire, keyed on the entry's name; it is never the
protection for a column.
"""

from typing import Any, cast

from gateway.exceptions.shared_exceptions import UnresolvedRedactionError

# Markers must be narrow: "auth" would mask ``auth_type`` and ``auth_url``, and an operator cannot
# read back a setting the mask covers.
_SECRET_LOOKING_KEY_SUBSTRINGS = (
    "authorization",
    "bearer",
    "credential",
    "jwt",
    "key",
    "passphrase",
    "password",
    "private",
    "pwd",
    "salt",
    "secret",
    "token",
)
REDACTED_VALUE = "***"
# Past this, a nested value is masked wholesale rather than walked. See _redact_node.
_MAX_NESTING_DEPTH = 16


def _looks_secret(key: str) -> bool:
    return any(marker in key.lower() for marker in _SECRET_LOOKING_KEY_SUBSTRINGS)


def _redact_node(node: Any, depth: int) -> Any:
    if depth >= _MAX_NESTING_DEPTH:
        # Fail closed: nothing legitimate nests this deep, and the alternative is a RecursionError
        # turning a read into a 500 or a depth the masking never reaches.
        return REDACTED_VALUE
    if isinstance(node, dict):
        return {
            key: REDACTED_VALUE if _looks_secret(str(key)) else _redact_node(value, depth + 1)
            for key, value in node.items()
        }
    if isinstance(node, list):
        return [_redact_node(item, depth + 1) for item in node]
    return node


def redact_secret_like_values(values: dict[str, Any] | None) -> dict[str, Any] | None:
    """A matching key masks its whole value, and bare list elements are never masked, which
    ``restore_redacted_values`` relies on.
    """
    if values is None:
        return None
    # The depth bound cannot fire at the root, so the result is a dict.
    return cast(dict[str, Any], _redact_node(values, 0))


def _restore_node(incoming: Any, stored: Any, depth: int) -> Any:
    if depth >= _MAX_NESTING_DEPTH:
        # Masking never reaches this deep: a subtree at the bound was masked whole as its parent's
        # value.
        return incoming
    if isinstance(incoming, dict):
        stored_map = stored if isinstance(stored, dict) else {}
        return {
            key: stored_map[key]
            if value == REDACTED_VALUE and key in stored_map
            else _restore_node(value, stored_map.get(key), depth + 1)
            for key, value in incoming.items()
        }
    if isinstance(incoming, list):
        return _restore_list(incoming, stored if isinstance(stored, list) else [], depth)
    return incoming


def _carries_mask(node: Any, depth: int) -> bool:
    if depth > _MAX_NESTING_DEPTH:
        return False
    if isinstance(node, dict):
        return any(value == REDACTED_VALUE or _carries_mask(value, depth + 1) for value in node.values())
    if isinstance(node, list):
        return any(_carries_mask(item, depth + 1) for item in node)
    # Masking puts a bare element in a list only at the bound.
    return node == REDACTED_VALUE and depth >= _MAX_NESTING_DEPTH


def _restore_list(incoming: list[Any], stored: list[Any], depth: int) -> list[Any]:
    """A list element has no key, so an untouched entry is matched by content against its masked
    form; an edited entry still carrying the mask is refused.
    """
    masked = [_redact_node(item, depth + 1) for item in stored]
    if masked == incoming:
        return list(stored)
    out: list[Any] = []
    for item in incoming:
        matches = [pos for pos, form in enumerate(masked) if form == item]
        if matches and all(stored[pos] == stored[matches[0]] for pos in matches):
            out.append(stored[matches[0]])
        elif _carries_mask(item, depth + 1):
            raise UnresolvedRedactionError
        else:
            out.append(item)
    return out


def carries_redaction(values: dict[str, Any] | None) -> bool:
    return values is not None and _carries_mask(values, 0)


def stored_secrets_survive(stored: dict[str, Any] | None, submitted: dict[str, Any] | None, *, sent: bool) -> bool:
    if sent:
        return carries_redaction(submitted)
    return stored is not None and redact_secret_like_values(stored) != stored


def without_secrets(stored: dict[str, Any] | None) -> dict[str, Any] | None:
    """The top-level entries masking leaves alone, which is what may follow an endpoint that is not
    the one they were entered for.
    """
    if stored is None:
        return None
    kept = {name: value for name, value in stored.items() if redact_secret_like_values({name: value}) == {name: value}}
    return kept or None


def changes_beside_secrets(before: dict[str, Any], after: dict[str, Any]) -> bool:
    """Any text, nested value or added or dropped argument can decide where a secret goes, while a
    number, switch or null names no destination; mask both sides first.
    """
    before = {name: value for name, value in before.items() if value is not None}
    after = {name: value for name, value in after.items() if value is not None}
    if before.keys() != after.keys():
        return True
    return any(
        old != new and not (isinstance(old, int | float) and isinstance(new, int | float))
        for old, new in ((before[name], after[name]) for name in before)
    )


def restore_is_unsafe(stored: dict[str, Any] | None, submitted: dict[str, Any] | None, *, sealed: bool) -> bool:
    """With nothing read back, either the mask would be stored as the value or the write would drop
    ciphertext the right key could still open.
    """
    return stored is None and (sealed or carries_redaction(submitted))


def restore_redacted_values(
    incoming: dict[str, Any] | None,
    stored: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """An entry whose value is exactly ``***`` keeps its stored value, so PATCH never writes ``***``
    over a credential.
    """
    if incoming is None:
        return None
    if not stored:
        return dict(incoming)
    return cast(dict[str, Any], _restore_node(incoming, stored, 0))
