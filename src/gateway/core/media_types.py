"""The media type a file's name and its declared type resolve to."""

import mimetypes


def guess_mime_type(filename: str | None, declared: str | None = None) -> str:
    """The media type for ``filename``: the declared one when it says something, else by extension."""
    if declared and declared != "application/octet-stream":
        return declared
    if filename:
        guessed, _ = mimetypes.guess_type(filename)
        if guessed:
            return guessed
    return declared or "application/octet-stream"


_TEXT_APPLICATION_TYPES = frozenset(
    {"json", "xml", "yaml", "x-yaml", "toml", "javascript", "x-sh", "x-python", "sql", "graphql", "octet-stream"}
)


def may_be_text(mime_type: str) -> bool:
    """Whether a file of this type may be shown as text.

    ``application/octet-stream`` counts, since it is what a file named without a known
    extension (``Makefile``) is stored as; its bytes still have to decode.
    """
    family, _, subtype = mime_type.partition(";")[0].strip().lower().partition("/")
    if family == "text":
        return True
    return family == "application" and (
        subtype in _TEXT_APPLICATION_TYPES or subtype.endswith(("+json", "+xml", "+yaml"))
    )
