from gateway.rate_limit import SlidingWindowLog
from gateway.types.key_scope import KeyScope

_rows = SlidingWindowLog()
_WINDOW_SEC = 60.0


def scope_refusal_row_due(api_key_id: str | None, scope: KeyScope) -> bool:
    """One Activity row per key and scope a minute, counted here and never against the owner's rate limits."""
    return _rows.hit(f"{api_key_id}:{scope.value}", 1, _WINDOW_SEC).allowed
