"""None of these carries a response body, a URL or a key: what a database answers can quote a
tenant's documents.
"""


class AnyVectorError(Exception): ...


class ProviderError(AnyVectorError):
    def __init__(self, provider: str, status: int | None, tag: str) -> None:
        self.provider = provider
        self.status = status
        self.tag = tag
        detail = tag if status is None else f"{tag}, HTTP {status}"
        super().__init__(f"{provider} call failed ({detail})")


class AuthenticationError(ProviderError):
    def __init__(self, provider: str, status: int | None) -> None:
        super().__init__(provider, status, "authentication")


class NotFoundError(ProviderError):
    def __init__(self, provider: str, status: int | None) -> None:
        super().__init__(provider, status, "collection_not_found")


class ProviderTimeoutError(ProviderError):
    def __init__(self, provider: str) -> None:
        super().__init__(provider, None, "timeout")


class DimensionMismatchError(ProviderError):
    def __init__(
        self, provider: str, status: int | None, *, expected: int | None = None, actual: int | None = None
    ) -> None:
        self.expected = expected
        self.actual = actual
        super().__init__(provider, status, "dimension_mismatch")


class DistanceMismatchError(ProviderError):
    def __init__(self, provider: str, *, expected: str, actual: str) -> None:
        self.expected = expected
        self.actual = actual
        super().__init__(provider, None, "distance_mismatch")


class WriteNotConfirmedError(ProviderError):
    def __init__(self, provider: str, state: str | None) -> None:
        self.state = state
        super().__init__(provider, 200, "write_not_confirmed")


class KeywordIndexError(ProviderError):
    _EXPLAINED = {
        "keyword_index_missing": "the collection has no keyword index that scores; create_collection builds it",
        "keyword_index_unscored": "the server did not keep keyword scoring on the index; it may predate it",
        "keyword_language_mismatch": "the keyword index was built for another language",
    }

    def __init__(
        self, provider: str, status: int | None, tag: str, *, found: str | None = None, asked: str | None = None
    ) -> None:
        super().__init__(provider, status, tag)
        self.found = found
        self.asked = asked
        self.args = (f"{provider} keyword search unavailable: {self._EXPLAINED[tag]}",)


class CapabilityNotSupportedError(AnyVectorError):
    def __init__(self, provider: str, capability: str) -> None:
        self.provider = provider
        self.capability = capability
        super().__init__(f"{provider} does not support {capability}")


class MissingSettingError(AnyVectorError):
    def __init__(self, provider: str, setting: str) -> None:
        self.provider = provider
        self.setting = setting
        super().__init__(f"{provider} needs {setting}: pass {setting}=")


class UnsupportedProviderError(AnyVectorError):
    def __init__(self, provider: str, supported: list[str]) -> None:
        self.provider = provider
        self.supported = supported
        super().__init__(f"unknown vector provider {provider!r}; supported: {', '.join(supported)}")
