"""A base has other URLs appended to it, so anything belonging at a URL's end would land in the
middle of the result.
"""

from urllib.parse import urlsplit


def normalize_link_url(value: str | None, field_name: str) -> str | None:
    """No message repeats the value, since it may carry a credential; userinfo is refused because
    these links reach unauthenticated readers.
    """
    normalized = (value or "").strip()
    if not normalized:
        return None
    msg = f"{field_name} must be an absolute http(s) URL"
    try:
        parsed = urlsplit(normalized)
        has_userinfo = parsed.username is not None or parsed.password is not None
        _ = parsed.port  # A port that is not a number raises here.
    except ValueError:
        raise ValueError(msg) from None
    # Checked ahead of scheme and host so a value wrong in both ways names the credential, which the
    # writer has to remove.
    if has_userinfo:
        msg = f"{field_name} must carry no username or password"
        raise ValueError(msg)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(msg)
    return normalized


def strip_path_slashes(url: str) -> str:
    """A slash ending a query value (``?edge=team/``) is part of that value, so stripping the whole
    string would alter it.
    """
    location, separator, query = url.partition("?")
    return f"{location.rstrip('/')}{separator}{query}"


def normalize_base_url(value: str | None, field_name: str, *, allow_query: bool, strip_slashes: bool) -> str | None:
    """Interior whitespace is refused because parsing drops it while storing keeps it, so the
    checked and used values would differ.
    """
    stripped = (value or "").strip()
    if not stripped:
        return None
    normalized = strip_path_slashes(stripped) if strip_slashes else stripped
    if not normalized:
        # Slashes alone, which would otherwise strip to empty and read as unset.
        msg = f"{field_name} must be an absolute http(s) URL"
        raise ValueError(msg)
    if any(character.isspace() for character in normalized):
        msg = f"{field_name} must carry no whitespace"
        raise ValueError(msg)
    if "#" in normalized:
        msg = f"{field_name} must carry no fragment"
        raise ValueError(msg)
    if not allow_query and "?" in normalized:
        msg = f"{field_name} must carry no query string"
        raise ValueError(msg)
    return normalize_link_url(normalized, field_name)
