"""A page DeepSeek cannot turn into markdown, such as a PDF or an empty body, fails with a 404
tagged ``not_found_error`` and no reason.
"""

from typing import Any

from any_fetch._api import AnyFetch
from any_fetch._errors import ProviderError, safe_tag
from any_fetch._response import read_json_object
from any_fetch._types import FetchedPage, ProviderMetadata


class DeepSeekProvider(AnyFetch):
    METADATA = ProviderMetadata(
        name="deepseek",
        doc_url="https://api-docs.deepseek.com/api/fetch",
        env_key="DEEPSEEK_API_KEY",
        env_api_base=None,
        requires_api_key=True,
        requires_api_base=False,
        default_api_base="https://api.deepseek.com",
        tier="production",
        max_urls_per_call=1,
        renders_javascript=False,
        # DeepSeek follows a redirect without saying where it led (seen live).
        reports_final_url=False,
        formats=["markdown"],
        options=[],
    )

    async def _fetch(self, url: str, *, max_chars: int | None, options: dict[str, Any]) -> FetchedPage:
        endpoint = f"{(self._api_base or '').rstrip('/')}/v1/tools/fetch"
        response = await self._http.request(
            "POST", endpoint, json={"url": url}, headers={"Authorization": f"Bearer {self._api_key or ''}"}
        )
        body = read_json_object(self.METADATA.name, response, error_tag=_error_tag)
        title, text = body.get("title"), body.get("content")
        if not isinstance(title, str) or not isinstance(text, str):
            raise ProviderError(DeepSeekProvider.METADATA.name, response.status_code, "unexpected_response")
        return FetchedPage(
            url=url,
            final_url=url,
            title=title,
            text=text[:max_chars],
            content_type="",
            cost_source="none",
            text_truncated=max_chars is not None and len(text) > max_chars,
            raw=body,
        )


def _error_tag(status: int, body: dict[str, Any]) -> str | None:
    error = body.get("error")
    return (safe_tag(error.get("type")) or safe_tag(error.get("code"))) if isinstance(error, dict) else None
