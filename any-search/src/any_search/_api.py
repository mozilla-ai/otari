from abc import ABC, abstractmethod
from collections.abc import Mapping
from types import TracebackType
from typing import Any, ClassVar, Self, get_args

import httpx

from any_search import _registry
from any_search._credentials import resolve_api_base, resolve_api_key
from any_search._errors import UnsupportedParameterError
from any_search._http import ProviderHttp
from any_search._logging import provider_call
from any_search._types import ProviderMetadata, SearchResult, TimeRange

DEFAULT_TIMEOUT = 15.0
"""Seconds per request when the caller names no timeout."""

SHARED_PARAMETERS = ("max_results", "time_range")
"""The parameters every provider takes beside its native options, which a host tells apart by this list."""


def shared_parameter_problems(parameters: Mapping[str, Any]) -> dict[str, str]:
    problems: dict[str, str] = {}
    count = parameters.get("max_results")
    if count is not None and (not isinstance(count, int) or isinstance(count, bool) or count < 1):
        problems["max_results"] = "max_results must be a whole number of at least 1"
    time_range = parameters.get("time_range")
    if time_range is not None and time_range not in get_args(TimeRange):
        problems["time_range"] = f"time_range must be one of {', '.join(get_args(TimeRange))}"
    return problems


class AnySearch(ABC):
    METADATA: ClassVar[ProviderMetadata]

    def __init__(
        self,
        *,
        api_key: str | None = None,
        api_base: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = resolve_api_key(self.METADATA, api_key)
        self._api_base = resolve_api_base(self.METADATA, api_base)
        self._http = ProviderHttp(self.METADATA.name, client, timeout)

    @classmethod
    def create(cls, provider: str, **kwargs: Any) -> "AnySearch":
        return _registry.create(provider, **kwargs)

    @classmethod
    def get_supported_providers(cls) -> list[str]:
        return _registry.get_supported_providers()

    @classmethod
    def get_provider_class(cls, provider: str) -> type["AnySearch"]:
        return _registry.get_provider_class(provider)

    @classmethod
    def get_provider_metadata(cls, provider: str) -> ProviderMetadata:
        return _registry.get_provider_metadata(provider)

    @property
    def metadata(self) -> ProviderMetadata:
        return self.METADATA

    async def search(
        self,
        query: str,
        *,
        max_results: int | None = None,
        time_range: TimeRange | None = None,
        **options: Any,
    ) -> SearchResult:
        """An error the provider signals inside a successful response is returned as
        ``SearchResult.error``, not raised.
        """
        known = {option.name for option in self.METADATA.options}
        for name in options:
            if name not in known:
                raise UnsupportedParameterError(self.METADATA.name, name)
        if problems := shared_parameter_problems({"max_results": max_results, "time_range": time_range}):
            raise ValueError("; ".join(problems.values()))
        with provider_call(self.METADATA.name):
            return await self._search(query, max_results=max_results, time_range=time_range, options=options)

    @abstractmethod
    async def _search(
        self,
        query: str,
        *,
        max_results: int | None,
        time_range: TimeRange | None,
        options: dict[str, Any],
    ) -> SearchResult: ...

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        await self.aclose()

    def __repr__(self) -> str:
        # The key and the base URL stay out: either can be a secret.
        return f"<{type(self).__name__} provider={self.METADATA.name!r}>"


async def asearch(
    provider: str,
    query: str,
    *,
    api_key: str | None = None,
    api_base: str | None = None,
    timeout: float | None = None,
    client: httpx.AsyncClient | None = None,
    max_results: int | None = None,
    time_range: TimeRange | None = None,
    **options: Any,
) -> SearchResult:
    settings = {"api_key": api_key, "api_base": api_base, "timeout": timeout, "client": client}
    passed = {name: value for name, value in settings.items() if value is not None}
    async with AnySearch.create(provider, **passed) as engine:
        return await engine.search(query, max_results=max_results, time_range=time_range, **options)
