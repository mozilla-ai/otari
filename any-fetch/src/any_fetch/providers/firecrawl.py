"""Firecrawl's default parsers parse every PDF page at 1 credit each with no ceiling, so the adapter
defaults to ``maxPages`` 100.
"""

from functools import partial
from typing import Any

import httpx

from any_fetch._api import AnyFetch
from any_fetch._errors import safe_tag
from any_fetch._response import read_json_object, unexpected_response
from any_fetch._types import FetchedPage, FetchError, OptionSpec, ProviderMetadata

DEFAULT_PARSERS: list[Any] = [{"type": "pdf", "maxPages": 100}, "image"]
"""The ``parsers`` sent when none is passed: Firecrawl's own, with a ceiling on the PDF pages parsed and billed."""

_PASSED_THROUGH = (
    "onlyMainContent",
    "includeTags",
    "excludeTags",
    "maxAge",
    "waitFor",
    "mobile",
    "timeout",
    "location",
    "removeBase64Images",
    "blockAds",
    "storeInCache",
)

# The statuses whose body is a sentence, not a code.
_STATUS_TAGS = {401: "unauthorized", 402: "payment_required", 429: "rate_limited"}


class FirecrawlProvider(AnyFetch):
    METADATA = ProviderMetadata(
        name="firecrawl",
        doc_url="https://docs.firecrawl.dev/api-reference/endpoint/scrape",
        env_key="FIRECRAWL_API_KEY",
        env_api_base=None,
        requires_api_key=True,
        requires_api_base=False,
        default_api_base="https://api.firecrawl.dev",
        tier="production",
        max_urls_per_call=1,
        # Firecrawl documents scraping "js-rendered sites" (https://docs.firecrawl.dev/features/scrape).
        renders_javascript=True,
        # Firecrawl answers with metadata.url, the page's URL after redirects (checked 2026-11-25).
        reports_final_url=True,
        formats=["markdown"],
        options=[
            OptionSpec(
                name="onlyMainContent",
                type="boolean",
                default=True,
                description="Leave out headers, navigation and footers.",
            ),
            OptionSpec(
                name="includeTags",
                type="array",
                description="HTML tags, classes or ids to keep, such as ['article', '.content'].",
            ),
            OptionSpec(
                name="excludeTags",
                type="array",
                description="HTML tags, classes or ids to leave out, such as ['nav', '#ads'].",
            ),
            OptionSpec(
                name="maxAge",
                type="integer",
                default=172800000,
                description=(
                    "Milliseconds a cached copy may be old, two days unless passed, seven at most; 0 always scrapes "
                    "the page as it is now."
                ),
            ),
            OptionSpec(
                name="waitFor",
                type="integer",
                default=0,
                description="Milliseconds to wait for the page to load before reading it, at most 60000.",
            ),
            OptionSpec(
                name="mobile",
                type="boolean",
                default=False,
                description="Read the page as a mobile device would.",
            ),
            OptionSpec(
                name="timeout",
                type="integer",
                default=60000,
                description=(
                    "Milliseconds Firecrawl may spend, 1000 to 300000. Give the fetcher a longer timeout: afetch's "
                    "timeout argument is the fetcher's, in seconds, so this option goes through fetch."
                ),
            ),
            OptionSpec(
                name="location",
                type="object",
                description='Where to read the page from, as {"country": "DE", "languages": ["de"]}.',
            ),
            OptionSpec(
                name="removeBase64Images",
                type="boolean",
                default=True,
                description="Replace inline base64 images in the Markdown with a placeholder, keeping their alt text.",
            ),
            OptionSpec(
                name="blockAds",
                type="boolean",
                default=True,
                description="Block ads and cookie pop-ups.",
            ),
            OptionSpec(
                name="storeInCache",
                type="boolean",
                default=True,
                description="Keep the page in Firecrawl's cache.",
            ),
            OptionSpec(
                name="parsers",
                type="array",
                default=DEFAULT_PARSERS,
                operator_only=True,
                description=(
                    "How PDFs and images are read. A PDF adds 1 Firecrawl credit per page parsed, so the default "
                    "parses the first 100 pages; a higher maxPages, or a pdf parser without one, reads and bills "
                    "more. A list turns off the parsers it leaves out. A host that enforces operator-only "
                    "metadata lets only trusted configuration set it, since it sets the cost of a PDF."
                ),
            ),
        ],
    )

    async def _fetch(self, url: str, *, max_chars: int | None, options: dict[str, Any]) -> FetchedPage:
        payload: dict[str, Any] = {"url": url, "formats": ["markdown"]}
        payload.update({name: options[name] for name in _PASSED_THROUGH if options.get(name) is not None})
        payload["parsers"] = DEFAULT_PARSERS if options.get("parsers") is None else options["parsers"]

        endpoint = f"{(self._api_base or '').rstrip('/')}/v2/scrape"
        headers = {"Authorization": f"Bearer {self._api_key or ''}"}
        response = await self._http.request("POST", endpoint, json=payload, headers=headers)
        body = read_json_object(self.METADATA.name, response, error_tag=_error_tag)
        success = body.get("success")
        if not isinstance(success, bool):
            raise _unexpected(response)
        if not success:
            return FetchedPage(
                url=url,
                final_url=url,
                text="",
                content_type="",
                cost_source="none",
                error=FetchError(tag=safe_tag(body.get("code")) or "unsuccessful"),
                raw=body,
            )
        data = body.get("data")
        metadata = data.get("metadata") if isinstance(data, dict) else None
        if not isinstance(data, dict) or not isinstance(metadata, dict):
            raise _unexpected(response)
        text, final_url = data.get("markdown"), metadata.get("url")
        content_type = metadata.get("contentType", "")
        if not isinstance(text, str) or not isinstance(final_url, str) or not final_url:
            raise _unexpected(response)
        if not isinstance(content_type, str):
            raise _unexpected(response)
        return FetchedPage(
            url=url,
            final_url=final_url,
            title=_title(metadata.get("title", ""), response),
            text=text[:max_chars],
            content_type=content_type,
            cost_source="none",
            text_truncated=max_chars is not None and len(text) > max_chars,
            raw=body,
        )


def _error_tag(status: int, body: dict[str, Any]) -> str | None:
    return _STATUS_TAGS.get(status) or safe_tag(body.get("code"))


_unexpected = partial(unexpected_response, FirecrawlProvider.METADATA.name)


def _title(title: Any, response: httpx.Response) -> str:
    """Firecrawl documents ``metadata.title`` as a string or a list of strings."""
    if isinstance(title, str):
        return title
    if not isinstance(title, list) or not all(isinstance(part, str) for part in title):
        raise _unexpected(response)
    return title[0] if title else ""
