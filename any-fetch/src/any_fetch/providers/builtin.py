from typing import Any

from any_fetch._api import AnyFetch
from any_fetch._errors import BuiltinNotRegisteredError
from any_fetch._types import BuiltinFactory, BuiltinFetcher, FetchedPage, ProviderMetadata

_factory: BuiltinFactory | None = None


def register(factory: BuiltinFactory) -> None:
    global _factory
    _factory = factory


def is_registered() -> bool:
    return _factory is not None


class BuiltinProvider(AnyFetch):
    METADATA = ProviderMetadata(
        name="builtin",
        doc_url="https://github.com/mozilla-ai/otari/tree/main/any-fetch#the-builtin-provider",
        env_key=None,
        env_api_base=None,
        requires_api_key=False,
        requires_api_base=False,
        default_api_base=None,
        tier="production",
        max_urls_per_call=1,
        renders_javascript=False,
        # The host's fetcher follows redirects itself, one hop at a time.
        reports_final_url=True,
        formats=["markdown"],
        options=[],
    )

    def __init__(self, **kwargs: Any) -> None:
        if _factory is None:
            raise BuiltinNotRegisteredError()
        super().__init__()
        self._fetcher: BuiltinFetcher = _factory(**kwargs)

    async def _fetch(self, url: str, *, max_chars: int | None, options: dict[str, Any]) -> FetchedPage:
        return await self._fetcher.fetch(url, max_chars=max_chars)

    async def aclose(self) -> None:
        try:
            await self._fetcher.aclose()
        finally:
            await super().aclose()
