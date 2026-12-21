"""Without ``metadata: true`` Tabstack puts metadata in the text as YAML front matter, which its
documentation advises against parsing.
"""

from functools import partial
from typing import Any

import httpx

from any_fetch._api import AnyFetch
from any_fetch._response import read_json_object, unexpected_response
from any_fetch._types import FetchedPage, OptionSpec, ProviderMetadata


class TabstackProvider(AnyFetch):
    METADATA = ProviderMetadata(
        name="tabstack",
        doc_url="https://docs.tabstack.ai/api/resources/extract/methods/markdown",
        env_key="TABSTACK_API_KEY",
        # The variable Tabstack's own SDKs read.
        env_api_base="TABSTACK_BASE_URL",
        requires_api_key=True,
        requires_api_base=False,
        default_api_base="https://api.tabstack.ai/v1",
        tier="production",
        max_urls_per_call=1,
        # With effort "max", which renders the page in a headless browser.
        renders_javascript=True,
        # Tabstack answers with the URL as asked, even after a redirect.
        reports_final_url=False,
        formats=["markdown"],
        options=[
            OptionSpec(
                name="content",
                type="string",
                enum=["main", "full"],
                default="main",
                description="main is the page's main content; full is the whole page, navigation and footer included.",
            ),
            OptionSpec(
                name="effort",
                type="string",
                enum=["min", "standard", "max"],
                default="standard",
                description=(
                    "How hard Tabstack works to fetch the page: min fetches the HTML with no fallback (1 to 5 s), "
                    "standard adds light JavaScript handling (3 to 15 s), and max renders the page in a browser "
                    "(15 to 60 s), so raise the timeout to match."
                ),
            ),
            OptionSpec(
                name="geo_target",
                type="object",
                description='Fetch through a proxy in a country, as {"country": "GB"} (ISO 3166-1 alpha-2).',
            ),
            OptionSpec(name="nocache", type="boolean", description="Fetch the page afresh rather than from the cache."),
        ],
    )

    async def _fetch(self, url: str, *, max_chars: int | None, options: dict[str, Any]) -> FetchedPage:
        payload: dict[str, Any] = {"url": url, "metadata": True, **options}

        endpoint = f"{(self._api_base or '').rstrip('/')}/extract/markdown"
        response = await self._http.request(
            "POST", endpoint, json=payload, headers={"Authorization": f"Bearer {self._api_key or ''}"}
        )
        # An error body is a sentence that can quote the URL, so only the status is kept.
        body = read_json_object(self.METADATA.name, response)
        text, final_url = body.get("content"), body.get("url")
        if not isinstance(text, str) or not isinstance(final_url, str) or not final_url:
            raise _unexpected(response)
        return FetchedPage(
            url=url,
            final_url=final_url,
            title=_title(body, response),
            text=text[:max_chars],
            # Tabstack returns extracted text and does not say what the page was served as.
            content_type="",
            cost_source="none",
            text_truncated=max_chars is not None and len(text) > max_chars,
            raw=body,
        )


_unexpected = partial(unexpected_response, TabstackProvider.METADATA.name)


def _title(body: dict[str, Any], response: httpx.Response) -> str:
    if "metadata" not in body:
        return ""
    metadata = body["metadata"]
    if not isinstance(metadata, dict):
        raise _unexpected(response)
    title = metadata.get("title", "")
    if not isinstance(title, str):
        raise _unexpected(response)
    return title
