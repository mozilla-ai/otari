"""The errors any_vector raises.

None of them carries a response body, a URL or a key: a host logs and returns
these, and what a database answers can quote a tenant's documents.
"""


class AnyVectorError(Exception):
    """Base of every error any_vector raises."""


class ProviderError(AnyVectorError):
    """The database failed the call, or could not be reached. ``tag`` names why, in the library's words."""

    def __init__(self, provider: str, status: int | None, tag: str) -> None:
        self.provider = provider
        self.status = status
        self.tag = tag
        detail = tag if status is None else f"{tag}, HTTP {status}"
        super().__init__(f"{provider} call failed ({detail})")


class AuthenticationError(ProviderError):
    """The database refused the API key, or wanted one and got none."""

    def __init__(self, provider: str, status: int | None) -> None:
        super().__init__(provider, status, "authentication")


class NotFoundError(ProviderError):
    """The collection does not exist."""

    def __init__(self, provider: str, status: int | None) -> None:
        super().__init__(provider, status, "collection_not_found")


class ProviderTimeoutError(ProviderError):
    """The database did not answer within the timeout."""

    def __init__(self, provider: str) -> None:
        super().__init__(provider, None, "timeout")


class DimensionMismatchError(ProviderError):
    """A vector's length is not the collection's dimension, or a collection exists with another dimension or distance.

    ``expected`` and ``actual`` are the two lengths where the database said them.
    """

    def __init__(
        self, provider: str, status: int | None, *, expected: int | None = None, actual: int | None = None
    ) -> None:
        self.expected = expected
        self.actual = actual
        super().__init__(provider, status, "dimension_mismatch")


class CapabilityNotSupportedError(AnyVectorError):
    """The call needs a capability the provider does not declare. Raised before any request is sent."""

    def __init__(self, provider: str, capability: str) -> None:
        self.provider = provider
        self.capability = capability
        super().__init__(f"{provider} does not support {capability}")


class MissingSettingError(AnyVectorError):
    """The provider needs a setting, such as a base URL, that was not passed."""

    def __init__(self, provider: str, setting: str) -> None:
        self.provider = provider
        self.setting = setting
        super().__init__(f"{provider} needs {setting}: pass {setting}=")


class UnsupportedProviderError(AnyVectorError):
    """A provider name this package does not serve."""

    def __init__(self, provider: str, supported: list[str]) -> None:
        self.provider = provider
        self.supported = supported
        super().__init__(f"unknown vector provider {provider!r}; supported: {', '.join(supported)}")
