from typing import TYPE_CHECKING, Any

from any_search._errors import UnsupportedProviderError
from any_search._types import ProviderMetadata

if TYPE_CHECKING:
    from any_search._api import AnySearch


def _providers() -> dict[str, type["AnySearch"]]:
    # Imported on first use: each provider subclasses AnySearch, whose module imports this one.
    from any_search.providers.brave import BraveProvider
    from any_search.providers.deepseek import DeepSeekProvider
    from any_search.providers.exa import ExaProvider
    from any_search.providers.fake import FakeProvider
    from any_search.providers.firecrawl import FirecrawlProvider
    from any_search.providers.keenable import KeenableProvider
    from any_search.providers.mojeek import MojeekProvider
    from any_search.providers.perplexity import PerplexityProvider
    from any_search.providers.searchapi import SearchApiProvider
    from any_search.providers.searxng import SearxngProvider
    from any_search.providers.serply import SerplyProvider
    from any_search.providers.specstream import SpecStreamProvider
    from any_search.providers.synthetic import SyntheticProvider
    from any_search.providers.tavily import TavilyProvider
    from any_search.providers.tinyfish import TinyFishProvider
    from any_search.providers.youdotcom import YouDotComProvider

    return {
        provider.METADATA.name: provider
        for provider in (
            BraveProvider,
            DeepSeekProvider,
            ExaProvider,
            FakeProvider,
            FirecrawlProvider,
            KeenableProvider,
            MojeekProvider,
            PerplexityProvider,
            SearchApiProvider,
            SearxngProvider,
            SerplyProvider,
            SpecStreamProvider,
            SyntheticProvider,
            TavilyProvider,
            TinyFishProvider,
            YouDotComProvider,
        )
    }


def get_supported_providers() -> list[str]:
    return sorted(_providers())


def get_provider_class(provider: str) -> type["AnySearch"]:
    providers = _providers()
    if provider not in providers:
        raise UnsupportedProviderError(provider, sorted(providers))
    return providers[provider]


def get_provider_metadata(provider: str) -> ProviderMetadata:
    return get_provider_class(provider).METADATA


def create(provider: str, **kwargs: Any) -> "AnySearch":
    return get_provider_class(provider)(**kwargs)
