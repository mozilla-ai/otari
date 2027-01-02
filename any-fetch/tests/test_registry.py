"""Looking providers up by name, building them, and the host's builtin."""

from collections.abc import Iterator
from typing import Any

import pytest

from any_fetch import (
    AnyFetch,
    BuiltinNotRegisteredError,
    FetchedPage,
    UnsupportedParameterError,
    UnsupportedProviderError,
    afetch,
    shared_parameter_problems,
)
from any_fetch._http import ProviderHttp
from any_fetch.providers import builtin
from any_fetch.providers.builtin import BuiltinProvider
from any_fetch.providers.fake import FakeProvider


class _HostFetcher:
    """Stands in for the fetcher a host's factory builds."""

    def __init__(self, **settings: Any) -> None:
        self.settings = settings
        self.calls: list[tuple[str, int | None]] = []
        self.closed = False

    async def fetch(self, url: str, *, max_chars: int | None) -> FetchedPage:
        self.calls.append((url, max_chars))
        return FetchedPage(
            url=url, final_url=url, text="host text", content_type="text/html", cost_source="none", raw={}
        )

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture(autouse=True)
def _no_builtin(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    # Each test starts unregistered, and whatever it registers is undone after it.
    monkeypatch.setattr(builtin, "_factory", None)
    yield


def test_every_supported_provider_resolves_to_its_own_metadata() -> None:
    providers = AnyFetch.get_supported_providers()
    assert providers == sorted(providers)
    for name in providers:
        provider_class = AnyFetch.get_provider_class(name)
        assert AnyFetch.get_provider_metadata(name) is provider_class.METADATA
        assert provider_class.METADATA.name == name


def test_only_a_fetcher_that_follows_redirects_itself_reports_the_final_url() -> None:
    """DeepSeek, Exa, Olostep, Tabstack and You.com answer with the URL as asked even after a redirect.

    So a caller cannot check where a redirect the provider followed led. Firecrawl answers with the URL it
    found the page at.
    """
    reported = {
        name: AnyFetch.get_provider_metadata(name).reports_final_url for name in AnyFetch.get_supported_providers()
    }
    assert reported == {
        "builtin": True,
        "deepseek": False,
        "exa": False,
        "fake": True,
        "firecrawl": True,
        "olostep": False,
        "tabstack": False,
        "youdotcom": False,
    }


def test_provider_class_and_metadata() -> None:
    assert AnyFetch.get_provider_class("fake") is FakeProvider
    assert AnyFetch.get_provider_class("builtin") is BuiltinProvider
    assert AnyFetch.get_provider_metadata("builtin").tier == "production"


@pytest.mark.parametrize("lookup", ["create", "get_provider_class", "get_provider_metadata"])
def test_an_unknown_provider_is_refused_with_the_supported_ones(lookup: str) -> None:
    with pytest.raises(UnsupportedProviderError, match="supported: " + ", ".join(AnyFetch.get_supported_providers())):
        getattr(AnyFetch, lookup)("nope")


@pytest.mark.asyncio
async def test_afetch_fetches_one_page() -> None:
    page = await afetch("fake", "https://example.com/", max_chars=3, account="acme")
    assert (page.text, page.text_truncated) == ("The", True)


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [0, "5", True])
async def test_a_max_chars_that_is_not_a_positive_whole_number_is_refused(value: Any) -> None:
    async with AnyFetch.create("fake") as fake:
        with pytest.raises(ValueError, match="max_chars"):
            await fake.fetch("https://example.com/", max_chars=value)


def test_shared_parameter_problems_name_each_refused_value_and_nothing_else() -> None:
    assert shared_parameter_problems({"max_chars": 0, "title": "anything"}).keys() == {"max_chars"}
    assert shared_parameter_problems({"max_chars": 500}) == {}
    assert shared_parameter_problems({"max_chars": None}) == {}


def test_builtin_before_registration_is_a_clear_error() -> None:
    with pytest.raises(BuiltinNotRegisteredError, match="register_builtin"):
        AnyFetch.create("builtin")


@pytest.mark.asyncio
async def test_builtin_passes_its_arguments_to_the_factory_and_wraps_what_it_builds() -> None:
    built: list[_HostFetcher] = []

    def factory(**settings: Any) -> _HostFetcher:
        built.append(_HostFetcher(**settings))
        return built[-1]

    AnyFetch.register_builtin(factory)
    client = object()
    async with AnyFetch.create("builtin", client=client, allow_private_hosts=False) as fetcher:
        assert isinstance(fetcher, BuiltinProvider)
        page = await fetcher.fetch("https://example.com/", max_chars=100)
    [host] = built
    assert host.settings == {"client": client, "allow_private_hosts": False}
    assert host.calls == [("https://example.com/", 100)]
    assert page.text == "host text"
    assert host.closed


@pytest.mark.asyncio
async def test_builtin_takes_no_native_option() -> None:
    AnyFetch.register_builtin(_HostFetcher)
    async with AnyFetch.create("builtin") as fetcher:
        with pytest.raises(UnsupportedParameterError):
            await fetcher.fetch("https://example.com/", render=True)


def test_registering_again_replaces_the_factory() -> None:
    first, second = _HostFetcher(), _HostFetcher()
    AnyFetch.register_builtin(lambda **settings: first)
    AnyFetch.register_builtin(lambda **settings: second)
    fetcher = AnyFetch.create("builtin")
    assert isinstance(fetcher, BuiltinProvider)
    assert fetcher._fetcher is second


class _FailingCloseFetcher(_HostFetcher):
    async def aclose(self) -> None:
        raise RuntimeError("host fetcher failed to close")


@pytest.mark.asyncio
async def test_builtin_closes_its_own_client_when_the_host_fetcher_fails_to_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed: list[bool] = []

    async def _record_close(self: ProviderHttp) -> None:
        closed.append(True)

    monkeypatch.setattr(ProviderHttp, "aclose", _record_close)
    AnyFetch.register_builtin(_FailingCloseFetcher)
    provider = AnyFetch.create("builtin")
    with pytest.raises(RuntimeError, match="failed to close"):
        await provider.aclose()
    assert closed == [True]
