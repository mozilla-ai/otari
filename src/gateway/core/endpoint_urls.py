from urllib.parse import parse_qsl, quote, urlencode, urlsplit, urlunsplit


def _path_end(url: str) -> int:
    ends = [index for index in (url.find("?"), url.find("#")) if index >= 0]
    return min(ends, default=len(url))


def bare_url(url: str) -> str:
    url = url.strip()
    end = _path_end(url)
    return url[:end].rstrip("/") + url[end:]


def url_path(url: str) -> str:
    return url[: _path_end(url)]


def url_spellings(url: str) -> tuple[str, str]:
    bare = bare_url(url)
    end = _path_end(bare)
    return bare, f"{bare[:end]}/{bare[end:]}"


def redact_url_secrets(value: str) -> str:
    """A lone userinfo component is masked whole as likely a bearer token; every query value is
    masked, since no key denylist can be complete.
    """
    try:
        parts = urlsplit(value)
    except ValueError:
        return "***"

    netloc = parts.netloc
    if parts.username is not None or parts.password is not None:
        # Taken as written, not via SplitResult.port, which raises ValueError on a malformed port;
        # this runs on stored URLs and must not raise.
        host_and_port = parts.netloc.rpartition("@")[2]
        if parts.password is not None:
            netloc = f"{parts.username or ''}:***@{host_and_port}"
        else:
            netloc = f"***@{host_and_port}"

    query = parts.query
    if query:
        pairs = parse_qsl(query, keep_blank_values=True)
        # quote_via with '*' left safe keeps the mask readable ('***', not '%2A%2A%2A').
        query = urlencode([(key, "***") for key, _ in pairs], quote_via=quote, safe="*")

    if netloc == parts.netloc and query == parts.query:
        return value
    return urlunsplit((parts.scheme, netloc, parts.path, query, parts.fragment))
