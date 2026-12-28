"""``result.page_metadata.status_code`` is 200 even for a page the site answered with a 404, so the
adapter does not read it.
"""

from typing import Any

from any_fetch._api import AnyFetch
from any_fetch._errors import safe_tag
from any_fetch._response import read_json_object, unexpected_response
from any_fetch._types import FetchedPage, OptionSpec, ProviderMetadata

_PASSED_THROUGH = ("wait_before_scraping", "country", "transformer", "remove_images")


class OlostepProvider(AnyFetch):
    METADATA = ProviderMetadata(
        name="olostep",
        doc_url="https://docs.olostep.com/features/scrapes",
        env_key="OLOSTEP_API_KEY",
        env_api_base=None,
        requires_api_key=True,
        requires_api_base=False,
        default_api_base="https://api.olostep.com",
        tier="production",
        max_urls_per_call=1,
        # Olostep documents scraping "js-rendered sites" (https://docs.olostep.com/features/scrapes).
        renders_javascript=True,
        # Olostep follows a redirect without saying where it led (seen live).
        reports_final_url=False,
        formats=["markdown"],
        options=[
            OptionSpec(
                name="wait_before_scraping",
                type="integer",
                description="Milliseconds to wait for the page to load before reading it.",
            ),
            OptionSpec(
                name="country",
                type="string",
                description="Country to load the page from, such as US or GB, or RANDOM.",
            ),
            OptionSpec(
                name="transformer",
                type="string",
                enum=["postlight", "none"],
                description="postlight removes ads and other unwanted content.",
            ),
            OptionSpec(
                name="remove_images",
                type="boolean",
                default=False,
                description="Leave images out of the Markdown.",
            ),
        ],
    )

    async def _fetch(self, url: str, *, max_chars: int | None, options: dict[str, Any]) -> FetchedPage:
        payload: dict[str, Any] = {"url_to_scrape": url, "formats": ["markdown"]}
        payload.update({name: options[name] for name in _PASSED_THROUGH if options.get(name) is not None})

        endpoint = f"{(self._api_base or '').rstrip('/')}/v1/scrapes"
        headers = {"Authorization": f"Bearer {self._api_key or ''}"}
        response = await self._http.request("POST", endpoint, json=payload, headers=headers)
        body = read_json_object(self.METADATA.name, response, error_tag=_error_tag)
        result = body.get("result")
        text = result.get("markdown_content") if isinstance(result, dict) else None
        if not isinstance(text, str):
            raise unexpected_response(self.METADATA.name, response)
        return FetchedPage(
            url=url,
            final_url=url,
            text=text[:max_chars],
            content_type="",
            cost_source="none",
            text_truncated=max_chars is not None and len(text) > max_chars,
            raw=body,
        )


def _error_tag(status: int, body: dict[str, Any]) -> str | None:
    return safe_tag(body.get("code"))
