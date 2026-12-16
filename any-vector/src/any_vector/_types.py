"""The provider-neutral types any_vector takes and returns."""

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
    """A metadata key: a letter or underscore, then letters, digits or underscores, at most 64 in all.

    No dots, so no database reads a key as a path into a nested object.
    """
    if not _KEY.fullmatch(key):
        raise ValueError("a metadata key is a letter or underscore, then letters, digits or underscores, at most 64")
    return key


def check_collection(name: str) -> str:
    """A collection name: letters, digits, ``_`` and ``-``, at most 128, so it is safe in a URL path."""
    if not _COLLECTION.fullmatch(name):
        raise ValueError("a collection name is 1 to 128 letters, digits, underscores or hyphens")
    return name


Key = Annotated[str, AfterValidator(check_key)]

RecordId = Annotated[StrictStr, Field(min_length=1, max_length=256)]
"""A record's id: any string of 1 to 256 characters."""


class Distance(StrEnum):
    """How a collection compares vectors. Whatever it is, a higher score is a better match."""

    COSINE = "cosine"
    DOT = "dot"
    EUCLIDEAN = "euclidean"


class Capability(StrEnum):
    """What a provider can do beyond the calls every provider must serve."""

    KEYWORD_SEARCH = "keyword_search"
    HYBRID_SEARCH = "hybrid_search"
    DELETE_BY_FILTER = "delete_by_filter"
    COUNT_BY_FILTER = "count_by_filter"


class _Frozen(BaseModel):
    # Frozen stops reassigning a field, not emptying a list held in one: an ``And`` whose clauses were
    # cleared would match every record. So an instance passed back in is validated again, as a dict would be.
    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")


# The filter model. A provider translates it; none reads a database's own syntax from the caller.


class Eq(_Frozen):
    """Metadata ``key`` equals ``value``, of the same type: ``1`` does not match ``True`` or ``"1"``.

    A float is not matched for equality, so it is not a filter value.
    """

    op: Literal["eq"] = "eq"
    key: Key
    value: StrictStr | StrictInt | StrictBool


class In(_Frozen):
    """Metadata ``key`` equals one of ``values``, all strings or all integers.

    Booleans are refused rather than read as integers, which would match nothing:
    ``eq(key, True)`` says the same thing.
    """

    op: Literal["in"] = "in"
    key: Key
    values: Annotated[list[StrictStr], Field(min_length=1)] | Annotated[list[StrictInt], Field(min_length=1)]


class And(_Frozen):
    """Every clause matches."""

    op: Literal["and"] = "and"
    clauses: Annotated[list["Filter"], Field(min_length=1)]


class Or(_Frozen):
    """At least one clause matches."""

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


# What a caller writes and reads.


def _finite(vector: list[float]) -> list[float]:
    if not vector:
        raise ValueError("a vector has at least one dimension")
    if not all(math.isfinite(value) for value in vector):
        raise ValueError("a vector holds finite numbers only")
    return vector


class Point(_Frozen):
    """One record to write: its id, its vector, the text it was made from, and metadata to filter on.

    ``id`` is any non-empty string up to 256 characters; a provider whose
    database takes other ids maps it and gives it back as it was written.
    """

    id: RecordId
    vector: Annotated[list[float], AfterValidator(_finite)]
    text: str = ""
    # NaN and infinity are not JSON, so a database could not store them.
    metadata: dict[Key, str | int | FiniteFloat | bool] = Field(default_factory=dict)


class Hit(_Frozen):
    """One search result. A higher ``score`` is always a better match, whatever the database or distance."""

    id: str
    score: float
    text: str
    metadata: dict[str, MetadataValue]


class Record(_Frozen):
    """One record read back by id.

    ``vector`` is the vector as the database stores it: a cosine collection
    may keep it scaled to unit length (Qdrant does), so compare directions,
    not values.
    """

    id: str
    text: str
    metadata: dict[str, MetadataValue]
    vector: list[float] | None = Field(default=None, repr=False)


class CollectionInfo(_Frozen):
    """What a collection is: its vectors' dimension and distance, and how many records it holds."""

    name: str
    dimension: int
    distance: Distance
    count: int


class ProviderMetadata(_Frozen):
    """What a host needs to know about a provider before it calls it."""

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
