from typing import TYPE_CHECKING, Any

from any_fetch._errors import UnsupportedProviderError
from any_fetch._types import BuiltinFactory, ProviderMetadata

if TYPE_CHECKING:
    from any_fetch._api import AnyFetch


def _providers() -> dict[str, type["AnyFetch"]]:
    # Imported on first use: each provider subclasses AnyFetch, whose module imports this one.
    from any_fetch.providers.builtin import BuiltinProvider
    from any_fetch.providers.deepseek import DeepSeekProvider
    from any_fetch.providers.exa import ExaProvider
    from any_fetch.providers.fake import FakeProvider
    from any_fetch.providers.firecrawl import FirecrawlProvider
    from any_fetch.providers.olostep import OlostepProvider
    from any_fetch.providers.tabstack import TabstackProvider
    from any_fetch.providers.youdotcom import YouDotComProvider

    return {
        provider.METADATA.name: provider
        for provider in (
            BuiltinProvider,
            DeepSeekProvider,
            ExaProvider,
            FakeProvider,
            FirecrawlProvider,
            OlostepProvider,
            TabstackProvider,
            YouDotComProvider,
        )
    }


def get_supported_providers() -> list[str]:
    return sorted(_providers())


def get_provider_class(provider: str) -> type["AnyFetch"]:
    providers = _providers()
    if provider not in providers:
        raise UnsupportedProviderError(provider, sorted(providers))
    return providers[provider]


def get_provider_metadata(provider: str) -> ProviderMetadata:
    return get_provider_class(provider).METADATA


def create(provider: str, **kwargs: Any) -> "AnyFetch":
    return get_provider_class(provider)(**kwargs)


def register_builtin(factory: BuiltinFactory) -> None:
    from any_fetch.providers import builtin

    builtin.register(factory)
