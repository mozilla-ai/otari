"""The search trace of an answer: the web searches the gateway ran for it, the pages it read and the citations.

A citation is a link the model wrote in the answer, as a Markdown link or a bare URL, to a result a
search returned or to a page that was read. The model is asked for none, so an answer without links
has no citations. Two addresses are one page when their host, path and query string match, and a
link with no query string also cites an address that only adds one.
Positions count Unicode characters of the answer's text.
"""

from __future__ import annotations

import re
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlsplit

from gateway.schemas.tools import (
    OtariSearchTrace,
    OtariSearchTraceCitation,
    OtariSearchTracePage,
    OtariSearchTraceResult,
    OtariSearchTraceResultRef,
    OtariSearchTraceSearch,
    OtariSearchTraceSpan,
)
from gateway.services.tools._combined_backend import owning_backend
from gateway.services.tools._web_display import hit_title
from gateway.services.tools._web_names import WEB_FETCH_TOOL_NAME
from gateway.services.web_retrieval_policy import canonicalize_host

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from gateway.services._tool_loop import ToolBackend
    from gateway.services.tools._web_fetch._backend import PageRead

OTARI_SEARCH_TRACE_FIELD = "otari_search_trace"

_RUN_BY = "otari"
# A URL stops at whitespace, at a bracket, double quote or backtick that closes what holds it, and
# at CJK punctuation; it keeps one level of its own parentheses, and the brackets of an IPv6 host.
_NOT_IN_A_URL = '\\s()<>"`{}\\]“”‘’«»…、。，：；！？「」『』（）【】《》'
_IN_A_URL = "(?:[^" + _NOT_IN_A_URL + "]|\\([^" + _NOT_IN_A_URL + "]*\\))"
_URL = "https?://(?:\\[[0-9A-Fa-f:.]+\\]" + _IN_A_URL + "*|" + _IN_A_URL + "+)"
# A label holds no bracket and is bounded, so a search over any text takes time in proportion to its length.
_MARKDOWN_LINK = re.compile(r"\[[^\[\]\n]{0,300}\]\((" + _URL + r")\)")
_BARE_URL = re.compile(_URL)
# What ends a sentence, closes Markdown emphasis or a quote, or ends a table cell after a bare URL.
# An address may end in one of these too, so a bare URL is read both with and without them.
_TRAILING_PUNCTUATION = ".,;:!?*_~'|"
_DEFAULT_PORTS = {"http": 80, "https": 443}
# The escapes of a path separator and of a percent sign.
_KEPT_ESCAPE = re.compile("%(2[Ff]|25)")


def page_reads(pool: ToolBackend) -> Mapping[str, PageRead]:
    """What each fetch of the request gave the model, by the ID its call is reported with."""
    reads = getattr(owning_backend(pool, WEB_FETCH_TOOL_NAME), "reads", None)
    return reads if isinstance(reads, dict) else {}


def search_trace(entries: Iterable[Mapping[str, Any]], reads: Mapping[str, PageRead], answer: str) -> dict[str, Any]:
    """``entries`` are a response's ``otari_tool_calls``; a call that has not ended is left out."""
    searches: list[OtariSearchTraceSearch] = []
    pages: list[OtariSearchTracePage] = []
    for entry in entries:
        if entry.get("status") not in ("completed", "failed"):
            continue
        if entry.get("type") == "web_search":
            searches.append(_search(entry))
        elif entry.get("type") == "web_fetch":
            pages.append(_page(entry, reads.get(str(entry.get("id")))))
    trace = OtariSearchTrace(searches=searches, pages=pages, citations=_citations(searches, pages, reads, answer))
    return trace.model_dump(mode="json")


def _error_code(entry: Mapping[str, Any]) -> str | None:
    error = entry.get("error")
    tag = error.get("tag") if isinstance(error, dict) else None
    return tag if isinstance(tag, str) and tag else None


def _dated(value: object) -> tuple[str | None, str | None]:
    """An absolute ISO 8601 date or time is the page's date; any other text stays as the provider wrote it."""
    if not isinstance(value, str) or not value.strip():
        return None, None
    try:
        datetime.fromisoformat(value.strip())
    except ValueError:
        return None, value
    return value, None


def _result(position: int, source: Mapping[str, Any]) -> OtariSearchTraceResult:
    published_date, published_date_text = _dated(source.get("published_date"))
    url, title = source["url"], source.get("title")
    return OtariSearchTraceResult(
        position=position,
        url=url,
        # A result that came with no title is shown under its URL, which is not a title.
        title=None if not title or title == hit_title("", url) else title,
        published_date=published_date,
        published_date_text=published_date_text,
        cited=False,
    )


def _search(entry: Mapping[str, Any]) -> OtariSearchTraceSearch:
    sources = entry.get("sources")
    failed = entry.get("status") == "failed"
    results: list[OtariSearchTraceResult] | None = [] if failed else None
    if isinstance(sources, list):
        with_url = [source for source in sources if isinstance(source, dict) and source.get("url")]
        results = [_result(position, source) for position, source in enumerate(with_url, start=1)]
    query = entry.get("query")
    return OtariSearchTraceSearch(
        id=entry.get("id"),
        run_by=_RUN_BY,
        called_from="model",
        status="failed" if failed else "completed",
        error_code=_error_code(entry),
        queries=[query] if isinstance(query, str) and query else [],
        results=results,
    )


def _page(entry: Mapping[str, Any], read: PageRead | None) -> OtariSearchTracePage:
    failed = entry.get("status") == "failed"
    return OtariSearchTracePage(
        id=entry.get("id"),
        run_by=_RUN_BY,
        called_from="model",
        status="failed" if failed else "completed",
        error_code=_error_code(entry),
        url=entry.get("url") or None,
        title=(hit_title(read.title, "") or None) if read is not None else None,
        retrieved_at=read.retrieved_at.isoformat() if read is not None else None,
        truncated=read.truncated if read is not None else None,
        text_chars=read.text_chars if read is not None else None,
    )


def _same_page_key(url: str) -> tuple[str, str]:
    """What two addresses of one page share: the host with the path in its own letter case, and the query string.

    The scheme, a leading ``www.``, a default port, a trailing slash and the fragment are left out,
    and a non-ASCII host or path equals its encoded form. An IPv6 host is in its shortest spelling
    and keeps its brackets, which tell it from its port. An address that cannot be parsed is its own key.
    """
    try:
        parts = urlsplit(url)
        host, port = (parts.hostname or "").removeprefix("www."), parts.port
    except ValueError:
        return url, ""
    if not host.isascii() or ":" in host:
        with suppress(ValueError):
            host = canonicalize_host(host).value
    if ":" in host:
        host = f"[{host}]"
    if port is not None and port != _DEFAULT_PORTS.get(parts.scheme.lower()):
        host = f"{host}:{port}"
    return host + _decoded(parts.path).rstrip("/"), parts.query


def _decoded(path: str) -> str:
    """A path with each escape as the character it stands for. The escape of a slash or of a percent
    sign is kept, since the path it is in is another path once decoded: ``/a%2Fb`` is not ``/a/b``.
    Escaped bytes that are no UTF-8 text stay apart from each other.
    """
    # ``unquote`` turns the doubled escape back into the one that is kept.
    kept = _KEPT_ESCAPE.sub(lambda escape: "%25" + escape.group(1).upper(), path)
    return unquote(kept, errors="surrogateescape")


class _Filed[T]:
    """What a link can cite, by address. The first one filed under an address keeps it."""

    def __init__(self) -> None:
        self._by_address: dict[str | tuple[str, str], T] = {}
        self._by_path: dict[str, T] = {}

    def __bool__(self) -> bool:
        return bool(self._by_address)

    def file(self, url: str, item: T) -> None:
        """An address with no host is no page, so nothing is filed under it."""
        place, query = _same_page_key(url)
        if not place:
            return
        self._by_address.setdefault(url, item)
        self._by_address.setdefault((place, query), item)
        self._by_path.setdefault(place, item)

    def find(self, link: str) -> T | None:
        """What is filed under the link's host, path and query string. A link with no query string
        also finds an address that only adds one, since a model often leaves it out.
        """
        place, query = _same_page_key(link)
        for address in (link, (place, query)):
            if address in self._by_address:
                return self._by_address[address]
        return None if query else self._by_path.get(place)


@dataclass(frozen=True, slots=True)
class WrittenLink:
    """A link as the model wrote it."""

    start: int
    # Where a Markdown link ends. A bare URL ends where the reading that is cited does.
    end: int | None
    # The addresses the text may be, the longest first. A Markdown link has one.
    readings: tuple[str, ...]


def _readings(written: str) -> tuple[str, ...]:
    """What a bare URL may be, the longest first: as written, without the punctuation after it, and
    up to its first non-ASCII character, where text that follows it with no space begins.
    """
    before_text = next((written[:at] for at, char in enumerate(written) if not char.isascii()), written)
    readings = (written, written.rstrip(_TRAILING_PUNCTUATION), before_text, before_text.rstrip(_TRAILING_PUNCTUATION))
    return tuple(dict.fromkeys(readings))


def links_in(answer: str) -> list[WrittenLink]:
    """Each link the model wrote, in the order written: a Markdown link whole, or a bare URL."""
    marked = [(match.start(), match.end(), match.group(1)) for match in _MARKDOWN_LINK.finditer(answer)]
    found = [WrittenLink(start, end, (url,)) for start, end, url in marked]
    at = 0
    for match in _BARE_URL.finditer(answer):
        # Both run left to right, so one pass over the Markdown links tells which bare URLs are inside one.
        while at < len(marked) and marked[at][1] <= match.start():
            at += 1
        if at < len(marked) and marked[at][0] <= match.start():
            continue
        found.append(WrittenLink(match.start(), None, _readings(match.group(0))))
    return sorted(found, key=lambda link: link.start)


def _citations(
    searches: list[OtariSearchTraceSearch],
    pages: list[OtariSearchTracePage],
    reads: Mapping[str, PageRead],
    answer: str,
) -> list[OtariSearchTraceCitation]:
    """A link is a citation when its address is a result's or a read page's; ``cited`` is set on the result.

    A read page answers to the address the model asked for and to the one it was served from. The
    entry's URL, which has no query string, stands in when the backend kept nothing of the page.
    A bare URL is the longest of its readings that is such an address, in its shortest spelling.
    """
    returned = _Filed[tuple[int, OtariSearchTraceResult]]()
    read = _Filed[int]()
    for search_index, search in enumerate(searches):
        for hit in search.results or []:
            returned.file(hit.url, (search_index, hit))
    for index, page in enumerate(pages):
        if page.status != "completed":
            continue
        kept = reads.get(page.id) if page.id else None
        for address in kept.addresses if kept is not None else (page.url,):
            if address:
                read.file(address, index)
    if not returned and not read:
        return []
    citations: list[OtariSearchTraceCitation] = []
    for link in links_in(answer):
        cited = [(reading, (returned.find(reading), read.find(reading))) for reading in link.readings]
        cited = [(reading, what) for reading, what in cited if what != (None, None)]
        if not cited:
            continue
        found, page_index = cited[0][1]
        url = [reading for reading, what in cited if what == cited[0][1]][-1]
        title = pages[page_index].title if page_index is not None else None
        result: OtariSearchTraceResultRef | None = None
        if found is not None:
            search_index, hit = found
            hit.cited = True
            title = hit.title or title
            result = OtariSearchTraceResultRef(search_index=search_index, position=hit.position)
        end = link.end if link.end is not None else link.start + len(url)
        citations.append(
            OtariSearchTraceCitation(
                url=url,
                title=title,
                claim_span=None,
                marker_span=OtariSearchTraceSpan(start_index=link.start, end_index=end),
                quote=None,
                result=result,
                page_index=page_index,
            )
        )
    return citations
