import math

MAX_RETRY_AFTER_SECONDS = 24 * 60 * 60


def bounded_retry_after(raw: object) -> str | None:
    """The result is a re-serialized number, so no peer-chosen text reaches a response header; an
    HTTP date is dropped as unbounded.
    """
    if not isinstance(raw, str):
        return None
    try:
        parsed = float(raw.strip())
    except ValueError:
        return None
    # NOTE: ``float`` accepts "inf" and "1e400", and ``math.ceil`` raises OverflowError on both.
    if not math.isfinite(parsed) or parsed < 0:
        return None
    return str(min(math.ceil(parsed), MAX_RETRY_AFTER_SECONDS))
