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
    """A vector's length is not the collection's dimension, or a collection exists with another dimension.

    ``expected`` and ``actual`` are the two lengths where the database said them.
    """

    def __init__(
        self, provider: str, status: int | None, *, expected: int | None = None, actual: int | None = None
    ) -> None:
        self.expected = expected
        self.actual = actual
        super().__init__(provider, status, "dimension_mismatch")


class DistanceMismatchError(ProviderError):
    """A collection exists with the dimension asked but another distance. ``expected`` is the collection's,
    ``actual`` the one asked."""

    def __init__(self, provider: str, *, expected: str, actual: str) -> None:
        self.expected = expected
        self.actual = actual
        super().__init__(provider, None, "distance_mismatch")


class WriteNotConfirmedError(ProviderError):
    """The database answered a write without confirming it applied it, so the next call may not see it.

    ``state`` is what it said instead: ``acknowledged`` (queued, not applied yet) or ``wait_timeout``
    (still applying when the database stopped waiting), or ``None`` for an answer it did not recognize.
    The write may still land. Retrying it is safe, since writing the same thing again leaves the same result.
    """

    def __init__(self, provider: str, state: str | None) -> None:
        self.state = state
        super().__init__(provider, 200, "write_not_confirmed")


class KeywordIndexError(ProviderError):
    """The collection's keyword index cannot serve keyword search as asked. ``tag`` says which way:

    - ``keyword_index_missing``: the collection has no keyword index, or one that does not score. Creating
      the collection again with ``create_collection`` builds or repairs it.
    - ``keyword_index_unscored``: the database accepted the index but did not keep its scoring, which a
      server too old for keyword search does.
    - ``keyword_language_mismatch``: the index was built for another language than the one asked.
      ``found`` and ``asked`` name the two (``None`` for words matched as written). Pass the language it was
      built with, or drop the collection and create it again.
    """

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
    """The call needs a capability the provider does not declare.

    Raised before the call itself is sent. On a provider built without ``capabilities`` that has not asked
    yet, finding out what it declares asks the server first.
    """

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
