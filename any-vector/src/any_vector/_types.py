import math
import re
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, FiniteFloat, StrictBool, StrictInt, StrictStr

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
_COLLECTION = re.compile(r"[A-Za-z0-9_-]{1,128}")

MetadataValue = str | int | float | bool
"""A metadata value: flat and never null, which every database stores the same way."""


def check_key(key: str) -> str:
    """No dots in a key, so no database reads it as a path into a nested object."""
    if not _KEY.fullmatch(key):
        raise ValueError("a metadata key is a letter or underscore, then letters, digits or underscores, at most 64")
    return key


def check_collection(name: str) -> str:
    if not _COLLECTION.fullmatch(name):
        raise ValueError("a collection name is 1 to 128 letters, digits, underscores or hyphens")
    return name


Key = Annotated[str, AfterValidator(check_key)]

RecordId = Annotated[StrictStr, Field(min_length=1, max_length=256)]
"""A record's id: any string of 1 to 256 characters."""


class Distance(StrEnum):
    COSINE = "cosine"
    DOT = "dot"
    EUCLIDEAN = "euclidean"


class Capability(StrEnum):
    KEYWORD_SEARCH = "keyword_search"
    HYBRID_SEARCH = "hybrid_search"
    DELETE_BY_FILTER = "delete_by_filter"
    COUNT_BY_FILTER = "count_by_filter"


class _Frozen(BaseModel):
    # Frozen stops reassigning a field, not emptying a list held in one, so an instance passed back
    # in is validated again.
    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")


class Eq(_Frozen):
    op: Literal["eq"] = "eq"
    key: Key
    value: StrictStr | StrictInt | StrictBool


class In(_Frozen):
    op: Literal["in"] = "in"
    key: Key
    values: Annotated[list[StrictStr], Field(min_length=1)] | Annotated[list[StrictInt], Field(min_length=1)]


class And(_Frozen):
    op: Literal["and"] = "and"
    clauses: Annotated[list["Filter"], Field(min_length=1)]


class Or(_Frozen):
    op: Literal["or"] = "or"
    clauses: Annotated[list["Filter"], Field(min_length=1)]


Filter = Annotated[Eq | In | And | Or, Field(discriminator="op")]
"""A condition on metadata. Build one with ``eq``, ``in_``, ``and_`` and ``or_``."""

And.model_rebuild()
Or.model_rebuild()


def eq(key: str, value: str | int | bool) -> Eq:
    return Eq(key=key, value=value)


def in_(key: str, values: list[str] | list[int]) -> In:
    return In(key=key, values=values)


def and_(*clauses: Eq | In | And | Or) -> And:
    return And(clauses=list(clauses))


def or_(*clauses: Eq | In | And | Or) -> Or:
    return Or(clauses=list(clauses))


def _finite(vector: list[float]) -> list[float]:
    if not vector:
        raise ValueError("a vector has at least one dimension")
    if not all(math.isfinite(value) for value in vector):
        raise ValueError("a vector holds finite numbers only")
    return vector


class Point(_Frozen):
    id: RecordId
    vector: Annotated[list[float], AfterValidator(_finite)]
    text: str = ""
    # NaN and infinity are not JSON, so a database could not store them.
    metadata: dict[Key, str | int | FiniteFloat | bool] = Field(default_factory=dict)


class Hit(_Frozen):
    id: str
    score: float
    text: str
    metadata: dict[str, MetadataValue]


class Record(_Frozen):
    """A cosine collection may store the vector scaled to unit length (Qdrant does), so compare
    directions, not values.
    """

    id: str
    text: str
    metadata: dict[str, MetadataValue]
    vector: list[float] | None = Field(default=None, repr=False)


class CollectionInfo(_Frozen):
    name: str
    dimension: int
    distance: Distance
    count: int


class ProviderMetadata(_Frozen):
    name: str
    description: str
    doc_url: str
    requires_api_key: bool
    tier: Literal["production", "test"]
    capabilities: frozenset[Capability]
    """The most the provider can declare; ``probe`` says what a given server declares."""
    max_dimension: int
    """The widest vectors a collection can hold."""
    upsert_batch: int
    """The most records one request carries: ``upsert`` sends more than this in several, one after another."""
    transport: Literal["http", "postgres"] = "http"
    """How the database is reached: ``http`` takes an ``httpx.AsyncClient`` as ``client`` and an ``http(s)`` address,
    ``postgres`` takes ``PostgresPools`` and a ``postgresql`` address."""
    max_text_bytes: int | None = None
    """The longest text a record can hold, in UTF-8. None where no text a caller would send reaches a limit."""
    default_api_base: str | None = None
    """The one address of a hosted service, used when the caller names none. None where each customer has their own."""
    default_region: str | None = None
    """Where collections go when the caller names no ``region``. None where a region cannot be chosen."""
