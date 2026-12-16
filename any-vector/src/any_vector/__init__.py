"""One interface to vector databases.

from any_vector import AnyVector, Point, eq

async with AnyVector.create("qdrant", api_base="http://localhost:6333") as store:
    await store.create_collection("docs", dimension=768)
    await store.upsert("docs", [Point(id="f1:0", vector=vector, text="...", metadata={"file_id": "f1"})])
    hits = await store.search("docs", query_vector, limit=5, filter=eq("file_id", "f1"))
"""

# The library's own version, bumped in the PR that changes the library. Set
# before the imports: ``_http`` reads it while this package is still importing.
__version__ = "0.3.0"

from any_vector._api import DEFAULT_TIMEOUT, AnyVector
from any_vector._errors import (
    AnyVectorError,
    AuthenticationError,
    CapabilityNotSupportedError,
    DimensionMismatchError,
    DistanceMismatchError,
    KeywordIndexError,
    MissingSettingError,
    NotFoundError,
    ProviderError,
    ProviderTimeoutError,
    UnsupportedProviderError,
    WriteNotConfirmedError,
)
from any_vector._types import (
    And,
    Capability,
    CollectionInfo,
    Distance,
    Eq,
    Filter,
    Hit,
    In,
    MetadataValue,
    Or,
    Point,
    ProviderMetadata,
    Record,
    and_,
    eq,
    in_,
    or_,
)

__all__ = [
    "DEFAULT_TIMEOUT",
    "And",
    "AnyVector",
    "AnyVectorError",
    "AuthenticationError",
    "Capability",
    "CapabilityNotSupportedError",
    "CollectionInfo",
    "DimensionMismatchError",
    "Distance",
    "DistanceMismatchError",
    "Eq",
    "Filter",
    "Hit",
    "In",
    "KeywordIndexError",
    "MetadataValue",
    "MissingSettingError",
    "NotFoundError",
    "Or",
    "Point",
    "ProviderError",
    "ProviderMetadata",
    "ProviderTimeoutError",
    "Record",
    "UnsupportedProviderError",
    "WriteNotConfirmedError",
    "__version__",
    "and_",
    "eq",
    "in_",
    "or_",
]
