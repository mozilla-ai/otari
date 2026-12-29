# Set before the imports: ``_http`` reads it while this package is still importing.
__version__ = "0.5.1"

from any_fetch._api import DEFAULT_TIMEOUT, SHARED_PARAMETERS, AnyFetch, afetch, shared_parameter_problems
from any_fetch._errors import (
    AnyFetchError,
    BuiltinNotRegisteredError,
    MissingCredentialError,
    ProviderError,
    UnsupportedParameterError,
    UnsupportedProviderError,
)
from any_fetch._logging import install as install_log_filter
from any_fetch._types import (
    BuiltinFactory,
    BuiltinFetcher,
    FetchedPage,
    FetchError,
    OptionSpec,
    ProviderMetadata,
)

__all__ = [
    "DEFAULT_TIMEOUT",
    "SHARED_PARAMETERS",
    "AnyFetch",
    "AnyFetchError",
    "BuiltinFactory",
    "BuiltinFetcher",
    "BuiltinNotRegisteredError",
    "FetchError",
    "FetchedPage",
    "MissingCredentialError",
    "OptionSpec",
    "ProviderError",
    "ProviderMetadata",
    "UnsupportedParameterError",
    "UnsupportedProviderError",
    "afetch",
    "install_log_filter",
    "shared_parameter_problems",
    "__version__",
]
