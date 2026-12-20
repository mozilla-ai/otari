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
