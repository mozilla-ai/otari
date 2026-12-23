"""You.com's default ``parse_effort``, ``standard``, bills each PDF page on top of the URL, so the
adapter defaults to ``lite``.
"""

from functools import partial
from typing import Any

import httpx

from any_fetch._api import AnyFetch
from any_fetch._errors import ProviderError, safe_tag
from any_fetch._response import read_json_object, unexpected_response
from any_fetch._types import FetchedPage, FetchError, OptionSpec, ProviderMetadata

DEFAULT_PARSE_EFFORT = "lite"
"""The PDF parse effort sent when none is passed: the tier that bills no PDF page."""

_PASSED_THROUGH = ("extraction_source", "timeout")

# The statuses whose body is the gateway's, not an error code.
_STATUS_TAGS = {401: "unauthorized", 403: "forbidden"}


class YouDotComProvider(AnyFetch):
    METADATA = ProviderMetadata(
        name="youdotcom",
        doc_url="https://you.com/docs/api-reference/extract",
        env_key="YDC_API_KEY",
        env_api_base=None,
        requires_api_key=True,
        requires_api_base=False,
        default_api_base="https://ydc-index.io",
        tier="production",
        max_urls_per_call=1,
        # You.com does not document running a page's scripts, and answered a page that needs them with its fallback.
        renders_javascript=False,
        # You.com answers with the URL as asked, even after a redirect (checked 2026-11-10).
        reports_final_url=False,
        formats=["markdown"],
        options=[
            OptionSpec(
                name="full_page",
                type="object",
                description=(
                    'Formats to return, as {"extraction_formats": ["markdown", "html"]}. Markdown is always requested. '
                    "HTML version, when additionally requested, is returned in raw output."
                ),
            ),
            OptionSpec(
                name="extraction_source",
                type="string",
                enum=["blend", "cache", "fetch"],
                default="blend",
                description=(
                    "blend uses a cached copy when You.com has one, else crawls live; cache never crawls and errors "
                    "not_cached when it has none; fetch always crawls live."
                ),
            ),
            OptionSpec(
                name="timeout",
                type="integer",
                default=30,
                description=(
                    "Seconds You.com may spend, 2 to 100, before a 504. Pass the fetcher a longer timeout: afetch's "
                    "timeout argument is the fetcher's, so this option goes through fetch."
                ),
            ),
            OptionSpec(
                name="parse_effort",
                type="string",
                enum=["lite", "standard"],
                default=DEFAULT_PARSE_EFFORT,
                cost_tier=True,
                description=(
                    "Parse effort for PDFs; no effect on web pages. lite, sent unless passed, reads the text "
                    "embedded in each page and adds no charge. standard, You.com's own default, handles complex "
                    "pages, such as charts, tables and images, through an advanced model, and adds a charge per "
                    "page in the PDF file."
                ),
            ),
        ],
    )

    async def _fetch(self, url: str, *, max_chars: int | None, options: dict[str, Any]) -> FetchedPage:
        payload: dict[str, Any] = {"url": url, "parse_effort": options.get("parse_effort") or DEFAULT_PARSE_EFFORT}
        payload.update({name: options[name] for name in _PASSED_THROUGH if options.get(name) is not None})
        full_page = options.get("full_page")
        if full_page is not None:
            payload["full_page"] = _with_markdown(full_page, self.METADATA.name)

        endpoint = f"{(self._api_base or '').rstrip('/')}/v1/extract"
        response = await self._http.request("POST", endpoint, json=payload, headers={"X-API-Key": self._api_key or ""})
        body = read_json_object(self.METADATA.name, response, error_tag=_error_tag)
        final_url, title = body.get("url", url), body.get("title", "")
        if not isinstance(final_url, str) or not isinstance(title, str):
            raise _unexpected(response)
        if "contents" not in body:
            tag = "not_cached" if payload.get("extraction_source") == "cache" else "nothing_extracted"
            return FetchedPage(
                url=url,
                final_url=final_url or url,
                title=title,
                text="",
                content_type="",
                cost_source="none",
                error=FetchError(tag=tag),
                raw=body,
            )
        text = _markdown(body["contents"], response)
        return FetchedPage(
            url=url,
            final_url=final_url or url,
            title=title,
            text=text[:max_chars],
            # You.com returns extracted text and does not say what the page was served as.
            content_type="",
            cost_source="none",
            text_truncated=max_chars is not None and len(text) > max_chars,
            raw=body,
        )


def _with_markdown(full_page: Any, provider: str) -> dict[str, Any]:
    if not isinstance(full_page, dict):
        raise ProviderError(provider, None, "invalid_option")
    formats = full_page.get("extraction_formats")
    if isinstance(formats, list) and formats and "markdown" not in formats:
        return {**full_page, "extraction_formats": ["markdown", *formats]}
    return dict(full_page)


def _error_tag(status: int, body: dict[str, Any]) -> str | None:
    """Only a code reaches the error: You.com's ``message`` can change wording and its ``details``
    can name the URL's host.
    """
    error = body.get("error")
    tag = _STATUS_TAGS.get(status)
    if tag is None and isinstance(error, dict):
        tag = safe_tag(error.get("code"))
    if status == 402:
        # The gateway in front of the API answers with a flat ``error`` of its own.
        tag = tag or safe_tag(error) or "payment_required"
    return tag


_unexpected = partial(unexpected_response, YouDotComProvider.METADATA.name)


def _markdown(contents: Any, response: httpx.Response) -> str:
    full_page = contents.get("full_page") if isinstance(contents, dict) else None
    markdown = full_page.get("markdown") if isinstance(full_page, dict) else None
    if not isinstance(markdown, str):
        raise _unexpected(response)
    return markdown
