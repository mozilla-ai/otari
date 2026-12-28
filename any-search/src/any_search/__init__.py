# Set before the imports: ``_http`` reads it while this package is still importing.
__version__ = "0.12.2"

from any_search._api import DEFAULT_TIMEOUT, SHARED_PARAMETERS, AnySearch, asearch, shared_parameter_problems
from any_search._errors import (
    AnySearchError,
    MissingCredentialError,
    ProviderError,
    UnsupportedParameterError,
    UnsupportedProviderError,
    UnsupportedValueError,
)
from any_search._logging import install as install_log_filter
from any_search._types import OptionSpec, ProviderMetadata, SearchError, SearchHit, SearchResult, TimeRange

__all__ = [
    "DEFAULT_TIMEOUT",
    "SHARED_PARAMETERS",
    "AnySearch",
    "AnySearchError",
    "MissingCredentialError",
    "OptionSpec",
    "ProviderError",
    "ProviderMetadata",
    "SearchError",
    "SearchHit",
    "SearchResult",
    "TimeRange",
    "UnsupportedParameterError",
    "UnsupportedProviderError",
    "UnsupportedValueError",
    "asearch",
    "install_log_filter",
    "shared_parameter_problems",
    "__version__",
]
